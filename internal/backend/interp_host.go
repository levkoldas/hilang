package backend

import (
	"errors"
	"io"
	"os"
	"syscall"
)

// hostFiles performs a run's system calls on the host, as the program's
// native code does: open, create, read, write and close act on real
// files, with descriptors numbered like the kernel's (the lowest free one
// from 3); a failure returns the negated errno. Writes to descriptor 1
// are collected (Interpretation.Stdout); descriptors 0 and 2 are the
// interpreter's standard input and error.
type hostFiles struct {
	files map[uint64]*os.File
}

// call performs system call name with argument values args.
func (h *hostFiles) call(in *irInterpreter, name string, args []uint64) uint64 {
	switch name {
	case sysOpen, sysCreate:
		path := make([]byte, 0, args[1])
		for i := range args[1] {
			c := in.loadByte(args[0] + i)
			if c == 0 {
				break
			}
			path = append(path, c)
		}
		var f *os.File
		var err error
		if name == sysOpen {
			f, err = os.Open(string(path))
		} else {
			f, err = os.OpenFile(string(path), os.O_WRONLY|os.O_CREATE|os.O_TRUNC, createMode)
		}
		if err != nil {
			return failure(err)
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
	case sysClose:
		f := h.files[args[0]]
		if f == nil {
			return negErrno(syscall.EBADF)
		}
		delete(h.files, args[0])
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

// closeAll closes the files a run left open, as the kernel does when a
// process exits: the program can no longer observe a failure.
func (h *hostFiles) closeAll() {
	for _, f := range h.files {
		_ = f.Close()
	}
	clear(h.files)
}

func failure(err error) uint64 {
	var errno syscall.Errno
	if errors.As(err, &errno) {
		return negErrno(errno)
	}
	return negErrno(syscall.EIO)
}

func negErrno(e syscall.Errno) uint64 { return -uint64(e) }
