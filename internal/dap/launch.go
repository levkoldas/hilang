package dap

import (
	"bytes"
	"debug/elf"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"hilang/internal/compiler"
)

// launchArgs are the arguments of a launch request.
type launchArgs struct {
	// Program is a HILANG source file, which hidap compiles, or an ELF
	// executable compiled by hic.
	Program string `json:"program"`
	// Args are the program's command-line arguments.
	Args []string `json:"args"`
	// Cwd is the program's working directory, against which relative
	// paths (the program, the line table's source files) are resolved;
	// empty selects the adapter's.
	Cwd         string   `json:"cwd"`
	StopOnEntry bool     `json:"stopOnEntry"`
	ModulePath  []string `json:"modulePath"`
	// Target is the triple a source is compiled for; empty selects the
	// host's.
	Target string `json:"target"`
	// Opt is the optimization level a source is compiled at; nil selects
	// hic's default, so the debugged binary is the one hic builds.
	Opt *int `json:"opt"`
}

// launchInfo is the body of the launch response: how the program runs.
type launchInfo struct {
	Mode    string `json:"mode"` // "native" or "interpreter"
	Program string `json:"program"`
	Target  string `json:"target,omitempty"`
	PID     int    `json:"pid,omitempty"`
	Reason  string `json:"reason,omitempty"`
}

func (l launchInfo) describe() string {
	if l.Mode == "native" {
		return fmt.Sprintf("hidap: debugging %s natively (process %d, target %s)\n", l.Program, l.PID, l.Target)
	}
	return fmt.Sprintf("hidap: running %s under the reference interpreter: %s\n", l.Program, l.Reason)
}

// nativeConfig is a program to debug natively.
type nativeConfig struct {
	exe  string
	prog *program
	hi   *hiModule
	args []string
	dir  string
	// stopOnEntry stops the program at the entry of main.
	stopOnEntry bool
	cleanup     func() error // removes a compiled executable
	output      func(category, text string)
}

// launch starts the program of a launch request, natively when the host
// can run its code and under the reference interpreter otherwise.
func launch(p launchArgs, output func(category, text string)) (session, launchInfo, error) {
	if p.Program == "" {
		return nil, launchInfo{}, errors.New("launch: no program")
	}
	dir := p.Cwd
	if dir == "" {
		wd, err := os.Getwd()
		if err != nil {
			return nil, launchInfo{}, fmt.Errorf("launch: %w", err)
		}
		dir = wd
	}
	program := p.Program
	if !filepath.IsAbs(program) {
		program = filepath.Join(dir, program)
	}
	data, err := os.ReadFile(program)
	if err != nil {
		return nil, launchInfo{}, fmt.Errorf("launch: %w", err)
	}
	if bytes.HasPrefix(data, []byte(elf.ELFMAG)) {
		return launchExecutable(p, program, data, dir, output)
	}
	return launchSource(p, program, data, dir, output)
}

// launchSource compiles a source for the host and debugs the executable,
// or interprets it when its target is not the host's.
func launchSource(p launchArgs, program string, src []byte, dir string, output func(string, string)) (session, launchInfo, error) {
	host, hostErr := compiler.HostTriple(false)
	target := p.Target
	if target == "" {
		if hostErr != nil {
			return nil, launchInfo{}, fmt.Errorf("launch: %w", hostErr)
		}
		target = host
	}
	if why := nativeUnsupported(target, host, hostErr); why != "" {
		s, err := newInterpSession(program, src, target, p.ModulePath, p.Args, p.StopOnEntry)
		if err != nil {
			return nil, launchInfo{}, err
		}
		return s, launchInfo{Mode: "interpreter", Program: program, Target: target, Reason: why}, nil
	}
	opt := compiler.Options{Target: target, Emit: "elf", ModulePath: p.ModulePath, SourcePath: program}
	if p.Opt != nil {
		opt.Opt, opt.OptSet = *p.Opt, true
	}
	image, rep, err := compiler.Compile(src, opt)
	if err != nil {
		return nil, launchInfo{}, fmt.Errorf("launch: %s", strings.TrimSpace(describeDiagnostics(rep.Diagnostics, err)))
	}
	tmp, err := os.MkdirTemp("", "hidap-")
	if err != nil {
		return nil, launchInfo{}, fmt.Errorf("launch: %w", err)
	}
	exe := filepath.Join(tmp, strings.TrimSuffix(filepath.Base(program), filepath.Ext(program)))
	if err := os.WriteFile(exe, image, 0o755); err != nil {
		return nil, launchInfo{}, errors.Join(fmt.Errorf("launch: %w", err), os.RemoveAll(tmp))
	}
	prog, hi, err := readDebugInfo(image, []string{program}, p.ModulePath, dir)
	if err != nil {
		return nil, launchInfo{}, errors.Join(fmt.Errorf("launch: %s: %w", exe, err), os.RemoveAll(tmp))
	}
	s, pid, err := nativeLaunch(nativeConfig{exe: exe, prog: prog, hi: hi, args: p.Args, dir: dir, stopOnEntry: p.StopOnEntry, output: output,
		cleanup: func() error { return os.RemoveAll(tmp) }})
	if err != nil {
		return nil, launchInfo{}, errors.Join(err, os.RemoveAll(tmp))
	}
	return s, launchInfo{Mode: "native", Program: program, Target: target, PID: pid}, nil
}

// launchExecutable debugs a compiled executable natively, or interprets
// the source compiled into it when the host cannot run its code.
func launchExecutable(p launchArgs, exe string, image []byte, dir string, output func(string, string)) (session, launchInfo, error) {
	// The compiled source is next to the executable or in the working
	// directory: the one whose content was compiled.
	prog, hi, err := readDebugInfo(image, []string{dir, filepath.Dir(exe)}, p.ModulePath, dir)
	if err != nil {
		return nil, launchInfo{}, fmt.Errorf("launch: %s: %w", exe, err)
	}
	host, hostErr := compiler.HostTriple(false)
	target := elfTriple(prog.machine)
	if hi != nil {
		target = hi.target
	}
	why := nativeUnsupported(target, host, hostErr)
	if why == "" {
		s, pid, err := nativeLaunch(nativeConfig{exe: exe, prog: prog, hi: hi, args: p.Args, dir: dir, stopOnEntry: p.StopOnEntry, output: output})
		if err != nil {
			return nil, launchInfo{}, err
		}
		return s, launchInfo{Mode: "native", Program: exe, Target: target, PID: pid}, nil
	}
	if hi == nil || hi.src == nil {
		return nil, launchInfo{}, fmt.Errorf("launch: %s: %s, and the source compiled into it is not found for the interpreter", exe, why)
	}
	s, err := newInterpSession(hi.srcPath, hi.src, target, p.ModulePath, p.Args, p.StopOnEntry)
	if err != nil {
		return nil, launchInfo{}, err
	}
	return s, launchInfo{Mode: "interpreter", Program: hi.srcPath, Target: target, Reason: why}, nil
}

// readDebugInfo reads an executable's debug information and manifest and
// locates the source files it names. The compiled source, recorded by its
// base name, is the first of primary (paths, or directories holding a
// file of that name) whose content the manifest says was compiled; an
// import, recorded by its path under its module-path directory, is in
// the first directory of modulePath holding it. Other names, and the
// compiled source when no candidate matches, are relative to dir, as are
// relative directories.
func readDebugInfo(image []byte, primary, modulePath []string, dir string) (*program, *hiModule, error) {
	prog, err := loadProgram(image)
	if err != nil {
		return nil, nil, err
	}
	abs := func(path string) string {
		if filepath.IsAbs(path) {
			return path
		}
		return filepath.Join(dir, path)
	}
	var candidates []string
	for _, c := range primary {
		c = abs(c)
		if info, err := os.Stat(c); err == nil && info.IsDir() {
			c = filepath.Join(c, filepath.FromSlash(prog.primary))
		}
		if !slices.Contains(candidates, c) {
			candidates = append(candidates, c)
		}
	}
	hi, err := loadHI(image, candidates)
	if err != nil {
		return nil, nil, err
	}
	// Without a manifest to match, the first candidate that exists.
	primaryPath := ""
	if hi != nil {
		primaryPath = hi.srcPath
	} else {
		for _, c := range candidates {
			if fileExists(c) {
				primaryPath = c
				break
			}
		}
	}
	prog.locateFiles(func(name string) string {
		switch {
		case name == "" || filepath.IsAbs(name):
			return name
		case name == prog.primary && primaryPath != "":
			return primaryPath
		}
		rel := filepath.FromSlash(name)
		for _, d := range modulePath {
			if path := filepath.Join(abs(d), rel); fileExists(path) {
				return path
			}
		}
		return filepath.Join(dir, rel)
	})
	return prog, hi, nil
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

// nativeUnsupported says why code for target cannot be debugged natively
// on this host, or "" when it can.
func nativeUnsupported(target, host string, hostErr error) string {
	switch {
	case hostErr != nil:
		return hostErr.Error()
	case nativeLaunch == nil:
		return fmt.Sprintf("native debugging is implemented for x86_64 and aarch64 Linux hosts, not %s", host)
	case target != host:
		return fmt.Sprintf("the host (%s) cannot run %s code natively; the interpreter stops only at source function calls", host, target)
	}
	return ""
}

// elfTriple is the Linux triple of an ELF machine, for executables
// without a manifest.
func elfTriple(m elf.Machine) string {
	switch m {
	case elf.EM_X86_64:
		return "x86_64-unknown-linux-gnu"
	case elf.EM_AARCH64:
		return "aarch64-unknown-linux-gnu"
	case elf.EM_RISCV:
		return "riscv64-unknown-linux-gnu"
	}
	return m.String()
}
