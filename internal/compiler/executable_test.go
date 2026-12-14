package compiler

import (
	"os"
	"syscall"
	"testing"
)

// writeExecutable writes an executable that the test then runs.
//
// The file is created, written and closed under syscall.ForkLock's read
// lock (golang.org/issue/22315). os/exec forks with the write lock held, so
// no child can be forked while the descriptor open for writing exists:
// otherwise a child forked by a parallel test would inherit it until its
// own exec, and running this file in that window fails with ETXTBSY.
func writeExecutable(t testing.TB, path string, data []byte) {
	t.Helper()
	syscall.ForkLock.RLock()
	defer syscall.ForkLock.RUnlock()
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o755)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}
