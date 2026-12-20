package build

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"unsafe"

	"golang.org/x/sys/unix"
)

// sandboxChildEnv carries the sandbox spec to the re-executed child.
const sandboxChildEnv = "HILANG_SANDBOX_CHILD"

// The re-executed binary enters the sandbox before anything else runs:
// it is already in fresh namespaces, sets up the file system, installs
// the seccomp filter and execs the action's command.
func init() {
	spec, ok := os.LookupEnv(sandboxChildEnv)
	if !ok {
		return
	}
	runtime.LockOSThread()
	if err := sandboxChild(spec); err != nil {
		fmt.Fprintln(os.Stderr, "hilang sandbox:", err)
		os.Exit(125)
	}
}

// startSandboxed starts spec's command in new user, mount, network, pid,
// IPC and UTS namespaces, with spec.Root as its root file system.
func startSandboxed(spec sandboxSpec, stdin io.Reader, stdout, stderr io.Writer) (*exec.Cmd, Enforcement, error) {
	self, err := os.Executable()
	if err != nil {
		return nil, Enforcement{}, fmt.Errorf("sandbox: %w", err)
	}
	encoded, err := json.Marshal(spec)
	if err != nil {
		return nil, Enforcement{}, err
	}
	cmd := exec.Command(self)
	cmd.Env = []string{sandboxChildEnv + "=" + string(encoded)}
	cmd.Stdin, cmd.Stdout, cmd.Stderr = stdin, stdout, stderr
	cmd.SysProcAttr = &syscall.SysProcAttr{
		Cloneflags: syscall.CLONE_NEWUSER | syscall.CLONE_NEWNS | syscall.CLONE_NEWNET |
			syscall.CLONE_NEWPID | syscall.CLONE_NEWIPC | syscall.CLONE_NEWUTS,
		UidMappings:                []syscall.SysProcIDMap{{ContainerID: 0, HostID: os.Getuid(), Size: 1}},
		GidMappings:                []syscall.SysProcIDMap{{ContainerID: 0, HostID: os.Getgid(), Size: 1}},
		GidMappingsEnableSetgroups: false,
		Pdeathsig:                  syscall.SIGKILL,
	}
	if err := cmd.Start(); err != nil {
		return nil, Enforcement{}, fmt.Errorf("sandbox: %w", err)
	}
	e := Enforcement{
		Kind:       "linux-namespaces",
		Namespaces: []string{"user", "mount", "network", "pid", "ipc", "uts"},
		Root:       "pivot_root into a private directory holding only the declared inputs at /work",
		Network:    "empty network namespace (loopback down, no interfaces)",
		Env:        envKeys(spec.Env),
		NoNewPrivs: true,
	}
	for _, b := range spec.Binds {
		e.ReadOnly = append(e.ReadOnly, b.Target)
	}
	if seccompArch() != 0 {
		e.Seccomp = "socket(2) for any family but AF_UNIX fails with EACCES"
	}
	return cmd, e, nil
}

func envKeys(env []string) []string {
	keys := make([]string, 0, len(env))
	for _, kv := range env {
		k, _, _ := strings.Cut(kv, "=")
		keys = append(keys, k)
	}
	return keys
}

func sandboxChild(encoded string) error {
	var spec sandboxSpec
	if err := json.Unmarshal([]byte(encoded), &spec); err != nil {
		return err
	}
	root := spec.Root
	if err := unix.Mount("", "/", "", unix.MS_REC|unix.MS_PRIVATE, ""); err != nil {
		return fmt.Errorf("make mounts private: %w", err)
	}
	// The new root must be a mount point for pivot_root.
	if err := unix.Mount(root, root, "", unix.MS_BIND|unix.MS_REC, ""); err != nil {
		return fmt.Errorf("bind root: %w", err)
	}
	for _, b := range spec.Binds {
		if err := bindReadOnly(b.Host, filepath.Join(root, b.Target)); err != nil {
			return fmt.Errorf("bind %s: %w", b.Host, err)
		}
	}
	tmp := filepath.Join(root, "tmp")
	if err := os.MkdirAll(tmp, 0o755); err != nil {
		return err
	}
	if err := unix.Mount("tmpfs", tmp, "tmpfs", unix.MS_NOSUID|unix.MS_NODEV, "size=1g,mode=1777"); err != nil {
		return fmt.Errorf("mount /tmp: %w", err)
	}
	old := filepath.Join(root, ".oldroot")
	if err := os.MkdirAll(old, 0o700); err != nil {
		return err
	}
	if err := unix.PivotRoot(root, old); err != nil {
		return fmt.Errorf("pivot_root: %w", err)
	}
	if err := unix.Chdir("/"); err != nil {
		return err
	}
	if err := unix.Unmount("/.oldroot", unix.MNT_DETACH); err != nil {
		return fmt.Errorf("detach old root: %w", err)
	}
	if err := os.Remove("/.oldroot"); err != nil {
		return err
	}
	if err := unix.Chdir(filepath.Join("/work", spec.Dir)); err != nil {
		return err
	}
	if err := unix.Prctl(unix.PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0); err != nil {
		return fmt.Errorf("no_new_privs: %w", err)
	}
	if err := installSeccomp(); err != nil {
		return fmt.Errorf("seccomp: %w", err)
	}
	argv0, err := lookPath(spec.Argv[0], spec.Env)
	if err != nil {
		return err
	}
	return unix.Exec(argv0, spec.Argv, spec.Env)
}

// bindReadOnly bind-mounts host onto target read-only, keeping the flags
// the kernel locks for mounts inherited into a user namespace.
func bindReadOnly(host, target string) error {
	info, err := os.Stat(host)
	if err != nil {
		return err
	}
	if info.IsDir() {
		err = os.MkdirAll(target, 0o755)
	} else {
		if err = os.MkdirAll(filepath.Dir(target), 0o755); err == nil {
			var f *os.File
			if f, err = os.OpenFile(target, os.O_CREATE|os.O_WRONLY, 0o644); err == nil {
				err = f.Close()
			}
		}
	}
	if err != nil {
		return err
	}
	if err := unix.Mount(host, target, "", unix.MS_BIND|unix.MS_REC, ""); err != nil {
		return err
	}
	var st unix.Statfs_t
	if err := unix.Statfs(target, &st); err != nil {
		return err
	}
	flags := uintptr(unix.MS_BIND | unix.MS_REMOUNT | unix.MS_RDONLY)
	for _, m := range [][2]int64{
		{unix.ST_NOSUID, unix.MS_NOSUID}, {unix.ST_NODEV, unix.MS_NODEV}, {unix.ST_NOEXEC, unix.MS_NOEXEC},
		{unix.ST_NOATIME, unix.MS_NOATIME}, {unix.ST_NODIRATIME, unix.MS_NODIRATIME}, {unix.ST_RELATIME, unix.MS_RELATIME},
	} {
		if st.Flags&m[0] != 0 {
			flags |= uintptr(m[1])
		}
	}
	return unix.Mount("", target, "", flags, "")
}

func lookPath(name string, env []string) (string, error) {
	if strings.Contains(name, "/") {
		return name, nil
	}
	path := ""
	for _, kv := range env {
		if v, ok := strings.CutPrefix(kv, "PATH="); ok {
			path = v
		}
	}
	for _, dir := range filepath.SplitList(path) {
		p := filepath.Join(dir, name)
		if info, err := os.Stat(p); err == nil && !info.IsDir() && info.Mode()&0o111 != 0 {
			return p, nil
		}
	}
	return "", fmt.Errorf("%s: not found on the sandbox PATH %q", name, path)
}

// seccompArch is the audit architecture of the filter, zero where no
// filter is built.
func seccompArch() uint32 {
	switch runtime.GOARCH {
	case "amd64":
		return unix.AUDIT_ARCH_X86_64
	case "arm64":
		return unix.AUDIT_ARCH_AARCH64
	}
	return 0
}

// installSeccomp denies creating sockets of any family but AF_UNIX; a
// system call from another architecture kills the process.
func installSeccomp() error {
	arch := seccompArch()
	if arch == 0 {
		return nil
	}
	const (
		ldAbs = unix.BPF_LD | unix.BPF_W | unix.BPF_ABS
		jeq   = unix.BPF_JMP | unix.BPF_JEQ | unix.BPF_K
		ret   = unix.BPF_RET | unix.BPF_K
	)
	// struct seccomp_data: nr at 0, arch at 4, args[0] at 16 (low word
	// first on these little-endian architectures).
	filter := []unix.SockFilter{
		{Code: ldAbs, K: 4},
		{Code: jeq, Jt: 1, Jf: 0, K: arch},
		{Code: ret, K: unix.SECCOMP_RET_KILL_PROCESS},
		{Code: ldAbs, K: 0},
		{Code: jeq, Jt: 0, Jf: 3, K: uint32(unix.SYS_SOCKET)},
		{Code: ldAbs, K: 16},
		{Code: jeq, Jt: 1, Jf: 0, K: unix.AF_UNIX},
		{Code: ret, K: unix.SECCOMP_RET_ERRNO | uint32(unix.EACCES)},
		{Code: ret, K: unix.SECCOMP_RET_ALLOW},
	}
	prog := unix.SockFprog{Len: uint16(len(filter)), Filter: &filter[0]}
	if _, _, errno := unix.Syscall(unix.SYS_SECCOMP, unix.SECCOMP_SET_MODE_FILTER, 0, uintptr(unsafe.Pointer(&prog))); errno != 0 {
		return errno
	}
	return nil
}
