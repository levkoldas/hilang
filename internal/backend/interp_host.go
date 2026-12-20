package backend

import (
	"errors"
	"io"
	"os"
	"syscall"
	"time"
)

// hostFiles performs a run's system calls on the host, as the program's
// Linux code does: open, create, append, opendir, read, write, close,
// statx, getdents64, unlink, rmdir, mkdir and rename act on real files,
// with descriptors numbered like the kernel's (the lowest free one from
// 3); a failure returns the negated errno. Writes to descriptor 1 are
// collected (Interpretation.Stdout); descriptors 0 and 2 are the
// interpreter's standard input and error.
type hostFiles struct {
	files map[uint64]*os.File
	// names holds the entries of each directory being read that
	// getdents has not returned yet.
	names map[uint64][]string
}

// path is the NUL-terminated path of at most n bytes at p.
func (in *irInterpreter) path(p, n uint64) string {
	path := make([]byte, 0, n)
	for i := range n {
		c := in.loadByte(p + i)
		if c == 0 {
			break
		}
		path = append(path, c)
	}
	return string(path)
}

// hostStart is the monotonic clock's origin.
var hostStart = time.Now()

// call performs system call name with argument values args.
func (h *hostFiles) call(in *irInterpreter, name string, args []uint64) uint64 {
	switch name {
	case sysOpen, sysCreate, sysAppend, sysOpenDir:
		path := in.path(args[0], args[1])
		var f *os.File
		var err error
		switch name {
		case sysOpen, sysOpenDir:
			f, err = os.Open(path)
		case sysCreate:
			f, err = os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, createMode)
		default:
			f, err = os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_APPEND, createMode)
		}
		if err != nil {
			return failure(err)
		}
		if name == sysOpenDir {
			if st, err := f.Stat(); err != nil || !st.IsDir() {
				_ = f.Close()
				return negErrno(syscall.ENOTDIR)
			}
		}
		if h.files == nil {
			h.files = map[uint64]*os.File{}
		}
		fd := uint64(3)
		for h.files[fd] != nil {
			fd++
		}
		h.files[fd] = f
		return fd
	case sysUnlink, sysRmdir, sysMkdir:
		path := in.path(args[0], args[1])
		var err error
		switch name {
		case sysUnlink:
			err = syscall.Unlink(path)
		case sysRmdir:
			err = syscall.Rmdir(path)
		default:
			err = syscall.Mkdir(path, mkdirMode)
		}
		if err != nil {
			return failure(err)
		}
		return 0
	case sysRename:
		if err := syscall.Rename(in.path(args[0], args[1]), in.path(args[2], args[3])); err != nil {
			return failure(err)
		}
		return 0
	case sysStatx:
		st, err := os.Stat(in.path(args[0], args[1]))
		if err != nil {
			return failure(err)
		}
		// stx_mode at 28, stx_size at 40, stx_mtime at 112.
		mode := uint64(st.Mode().Perm())
		switch {
		case st.IsDir():
			mode |= 0x4000
		case st.Mode().IsRegular():
			mode |= 0x8000
		}
		in.store(args[2]+24, mode<<32)
		in.store(args[2]+40, uint64(st.Size()))
		in.store(args[2]+112, uint64(st.ModTime().Unix()))
		in.store(args[2]+120, uint64(st.ModTime().Nanosecond()))
		return 0
	case sysGetdents:
		return h.getdents(in, args[0], args[1], args[2])
	case sysClockGettime:
		var ns int64
		switch args[0] {
		case 0:
			ns = time.Now().UnixNano()
		case 1:
			ns = int64(time.Since(hostStart))
		default:
			return negErrno(syscall.EINVAL)
		}
		in.store(args[1], uint64(ns/1e9))
		in.store(args[1]+8, uint64(ns%1e9))
		return 0
	case sysNanosleep:
		time.Sleep(time.Duration(int64(in.load(args[0]))*1e9 + int64(in.load(args[0]+8))))
		return 0
	case sysFutexWait:
		// The word changed: the waiting thread tries its lock again with
		// an atomic operation, which gives way to the other threads
		// (interp_threads.go), so the holder runs and releases it.
		return negErrno(syscall.EAGAIN)
	case sysFutexWake:
		return 0
	case sysClose:
		f := h.files[args[0]]
		if f == nil {
			return negErrno(syscall.EBADF)
		}
		delete(h.files, args[0])
		delete(h.names, args[0])
		if err := f.Close(); err != nil {
			return failure(err)
		}
		return 0
	case sysRead:
		f := h.files[args[0]]
		if args[0] == 0 {
			f = os.Stdin
		}
		if f == nil {
			return negErrno(syscall.EBADF)
		}
		buf := make([]byte, args[2])
		n, err := f.Read(buf)
		if err != nil && !errors.Is(err, io.EOF) {
			return failure(err)
		}
		for i := range n {
			in.storeByte(args[1]+uint64(i), buf[i])
		}
		return uint64(n)
	case sysMbind:
		// A placement hint: the interpreter's memory has no nodes.
		return 0
	case sysPoll:
		// The interpreter's descriptors are ready: its read blocks on
		// the host, as the native read after a successful poll would not.
		return 1
	case sysWrite:
		buf := make([]byte, args[2])
		for i := range buf {
			buf[i] = in.loadByte(args[1] + uint64(i))
		}
		var f *os.File
		switch args[0] {
		case 1:
			if in.stdout != nil {
				*in.stdout = append(*in.stdout, buf...)
			}
			return args[2]
		case 2:
			f = os.Stderr
		default:
			f = h.files[args[0]]
		}
		if f == nil {
			return negErrno(syscall.EBADF)
		}
		n, err := f.Write(buf)
		if err != nil {
			return failure(err)
		}
		return uint64(n)
	}
	return negErrno(syscall.ENOSYS)
}

// getdents writes struct linux_dirent64 records {inode, offset, length
// (16 bits), type, name NUL-terminated}, each 8-aligned, of directory fd's
// entries not returned yet into the n bytes at p: the bytes written, 0
// at the end.
func (h *hostFiles) getdents(in *irInterpreter, fd, p, n uint64) uint64 {
	f := h.files[fd]
	if f == nil {
		return negErrno(syscall.EBADF)
	}
	pending, read := h.names[fd]
	if !read {
		all, err := f.Readdirnames(-1)
		if err != nil {
			return failure(err)
		}
		if h.names == nil {
			h.names = map[uint64][]string{}
		}
		pending = all
	}
	at := uint64(0)
	for len(pending) > 0 {
		name := pending[0]
		size := (19 + uint64(len(name)) + 1 + 7) &^ 7
		if at+size > n {
			if at == 0 {
				return negErrno(syscall.EINVAL)
			}
			break
		}
		in.store(p+at, 1)
		in.store(p+at+8, 0)
		in.storeByte(p+at+16, byte(size))
		in.storeByte(p+at+17, byte(size>>8))
		in.storeByte(p+at+18, 0)
		for i := range len(name) {
			in.storeByte(p+at+19+uint64(i), name[i])
		}
		in.storeByte(p+at+19+uint64(len(name)), 0)
		at += size
		pending = pending[1:]
	}
	h.names[fd] = pending
	return at
}

// closeAll closes the files a run left open, as the kernel does when a
// process exits: the program can no longer observe a failure.
func (h *hostFiles) closeAll() {
	for _, f := range h.files {
		_ = f.Close()
	}
	clear(h.files)
	clear(h.names)
}

func failure(err error) uint64 {
	var errno syscall.Errno
	if errors.As(err, &errno) {
		return negErrno(errno)
	}
	return negErrno(syscall.EIO)
}

func negErrno(e syscall.Errno) uint64 { return -uint64(e) }
