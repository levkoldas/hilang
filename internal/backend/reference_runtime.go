package backend

import (
	"fmt"
	"strconv"
	"strings"
)

// Reference forms of the runtime functions (io.go, ioops.go): the build
// stage proves each generated runtime function equal to its form here
// (refRuntime). Parameters are read in order; the standard-output buffer
// hi%stdout is a word of pending bytes followed by stdoutCapacity bytes.
// A failed system call is a negated Linux errno on every system: under
// WASI the WASI errno indexes the table $errnos (wasiErrnos; EIO past its
// end).

// refForm is a runtime function's reference MIR by system (Linux, then
// WASI), by whether threads share the output (no, then yes: on Linux
// always, on Wasm with wasi-threads; reference_runtime_threads.go) and
// by whether standard output is buffered (no, then yes).
type refForm [2][2][2]string

// anySystem is the form of a function the same on every system.
func anySystem(unbuffered, buffered string) refForm {
	f := [2]string{unbuffered, buffered}
	return refForm{{f, f}, {f, f}}
}

// bySystem is the form of a function that differs only by system.
func bySystem(linux, wasi string) refForm {
	l, w := [2]string{linux, linux}, [2]string{wasi, wasi}
	return refForm{{l, l}, {w, w}}
}

// byThreads is the form of a function that differs only by whether
// threads share the output.
func byThreads(alone, shared [2]string) refForm {
	return refForm{{alone, shared}, {alone, shared}}
}

// refRuntimeText maps a runtime function to its reference forms.
var refRuntimeText = map[string]refForm{
	// hi%out (fd, p, n) writes n bytes at p to fd. Unbuffered, or for a
	// descriptor other than 1, that is hi%writeAll. Buffered, bytes that
	// fit after the pending ones are copied there; otherwise the pending
	// bytes are written first, then the new ones are copied to the start
	// of the buffer when shorter than it, or written directly. With
	// threads that is hi%outLocked, between hi%lock and hi%unlock.
	rtOut: byThreads([2]string{`func "hi%out" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  call v3 _ _ _ _ @"hi%writeAll" (v0 v1 v2)
  ret #0
`, `func "hi%out" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  if.ne v0 #1 "direct" "stdout"
block "direct":
  call v3 _ _ _ _ @"hi%writeAll" (v0 v1 v2)
  ret #0
block "stdout":
  dataaddr v4 _ _ _ _ @"hi%stdout"
  load v5 v4 #0 _ _
  add v6 v5 v2 _ _
  if.le v6 #65536 "fits" "spill"
block "fits":
  add v7 v5 #8 _ _
  br "loop_head"
block "spill":
  add v13 v4 #8 _ _
  call v14 _ _ _ _ @"hi%writeAll" (#1 v13 v5)
  if.lt v2 #65536 "restart" "large"
block "loop_head":
  phi v8 _ _ _ _ ["fits": #0, "loop_body": v9]
  if.lt v8 v2 "loop_body" "loop_exit"
block "loop_body":
  add v10 #0 v8 _ _
  loadb v11 v1 v10 _ _
  add v12 v7 v8 _ _
  storeb _ v4 v12 v11 _
  add v9 v8 #1 _ _
  br "loop_head"
block "loop_exit":
  store _ v4 #0 v6 _
  ret #0
block "restart":
  br "loop_head1"
block "large":
  store _ v4 #0 #0 _
  call v20 _ _ _ _ @"hi%writeAll" (#1 v1 v2)
  ret #0
block "loop_head1":
  phi v15 _ _ _ _ ["restart": #0, "loop_body1": v16]
  if.lt v15 v2 "loop_body1" "loop_exit1"
block "loop_body1":
  add v17 #0 v15 _ _
  loadb v18 v1 v17 _ _
  add v19 #8 v15 _ _
  storeb _ v4 v19 v18 _
  add v16 v15 #1 _ _
  br "loop_head1"
block "loop_exit1":
  store _ v4 #0 v2 _
  ret #0
`}, [2]string{refOutThreaded, refOutThreaded}),
	// hi%lock and hi%unlock take and release the output lock.
	rtLock:   anySystem(refLock, refLock),
	rtUnlock: anySystem(refUnlock, refUnlock),
	// hi%writeAll (fd, p, n) writes n bytes at p to fd, again after a
	// short write; a failed write exits ioErrorExitCode (77).
	rtWriteAll: anySystem(refWriteAll, refWriteAll),
	// hi%flush writes the pending bytes of the buffer and empties it.
	rtFlush: byThreads([2]string{refFlush, refFlush}, [2]string{refFlushThreaded, refFlushThreaded}),
	// hi%writeInt (fd, n, newline) writes n in decimal, then a newline
	// when newline is 1: digits right to left from position 30 of the
	// 32-byte scratch hi%digits, from negated remainders when n < 0 (so
	// MinInt64 prints), a '-' before them when n < 0.
	rtWriteInt: byThreads([2]string{refWriteInt, refWriteInt}, [2]string{refWriteIntThreaded, refWriteIntThreaded}),
	// hi%readAll (fd) reads fd to its end into one string grown in place
	// at the arena top by readAllChunk words (a growth not contiguous with
	// it exits 71), a NUL after the bytes; the unused tail returns to the
	// arena. Buffered, reading descriptor 0 flushes the output first. A
	// failed read exits 77.
	rtReadAll: anySystem(`func "hi%readAll" (int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  alloc v1 #8193 _ _ _
  add v2 v1 #8 _ _
  br "read_head"
block "read_head":
  phi v3 _ _ _ _ ["entry": #0, "grow_ok": v3, "read_more": v12]
  phi v4 _ _ _ _ ["entry": #65535, "grow_ok": v9, "read_more": v4]
  sub v5 v4 v3 _ _
  if.gt v5 #0 "read_chunk" "grow"
block "read_chunk":
  add v10 v2 v3 _ _
  sys v11 _ _ _ _ @"read" (v0 v10 v5)
  if.ge v11 #0 "io_error_ok" "io_error_trap"
block "grow":
  alloc v6 #8192 _ _ _
  add v7 v2 v4 _ _
  add v8 v7 #1 _ _
  if.eq v6 v8 "grow_ok" "grow_trap"
block "grow_ok":
  add v9 v4 #65536 _ _
  br "read_head"
block "grow_trap" cold:
  exit #71
block "io_error_ok":
  if.ne v11 #0 "read_more" "read_done"
block "io_error_trap" cold:
  exit #77
block "read_more":
  add v12 v3 v11 _ _
  br "read_head"
block "read_done":
  store _ v1 #0 v3 _
  storeb _ v2 v3 #0 _
  add v15 v3 #8 _ _
  sar v16 v15 #3 _ _
  shl v13 v16 #3 _ _
  add v14 v2 v13 _ _
  heapreset _ v14 _ _ _
  ret v2
`, `func "hi%readAll" (int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  if.eq v0 #0 "flush_stdin" "read"
block "flush_stdin":
  call v1 _ _ _ _ @"hi%flush"
  br "read"
block "read":
  alloc v2 #8193 _ _ _
  add v3 v2 #8 _ _
  br "read_head"
block "read_head":
  phi v4 _ _ _ _ ["read": #0, "grow_ok": v4, "read_more": v13]
  phi v5 _ _ _ _ ["read": #65535, "grow_ok": v10, "read_more": v5]
  sub v6 v5 v4 _ _
  if.gt v6 #0 "read_chunk" "grow"
block "read_chunk":
  add v11 v3 v4 _ _
  sys v12 _ _ _ _ @"read" (v0 v11 v6)
  if.ge v12 #0 "io_error_ok" "io_error_trap"
block "grow":
  alloc v7 #8192 _ _ _
  add v8 v3 v5 _ _
  add v9 v8 #1 _ _
  if.eq v7 v9 "grow_ok" "grow_trap"
block "grow_ok":
  add v10 v5 #65536 _ _
  br "read_head"
block "grow_trap" cold:
  exit #71
block "io_error_ok":
  if.ne v12 #0 "read_more" "read_done"
block "io_error_trap" cold:
  exit #77
block "read_more":
  add v13 v4 v12 _ _
  br "read_head"
block "read_done":
  store _ v2 #0 v4 _
  storeb _ v3 v4 #0 _
  add v16 v4 #8 _ _
  sar v17 v16 #3 _ _
  shl v14 v17 #3 _ _
  add v15 v3 v14 _ _
  heapreset _ v15 _ _ _
  ret v3
`),
	// hi%writeChar (fd, c) writes the UTF-8 encoding of the scalar value
	// c through hi%out: one to four bytes stored in the 8-byte scratch
	// hi%char, a lead byte (c, 0xC0 | c >> 6, 0xE0 | c >> 12 or
	// 0xF0 | c >> 18 below 0x80, 0x800, 0x10000 and above) and
	// continuation bytes 0x80 | (c >> 6k) & 63.
	rtWriteChar: byThreads([2]string{refWriteChar, refWriteChar}, [2]string{refWriteCharThreaded, refWriteCharThreaded}),
	// hi%open (path, mode) opens path relative to the working directory
	// (Linux openat; WASI path_open in the first preopened directory) to
	// read (mode 0), create or truncate (1), append (2) or list as a
	// directory (3): the descriptor or −errno; another mode is −EINVAL.
	rtOpen: bySystem(refOpenLinux, refOpenWasi),
	// hi%put (fd, p, n) writes n bytes at p to fd, again after a short
	// write: 0, the first −errno, or −EIO when a write makes no progress.
	// Buffered, pending standard output goes first when fd is 1. With
	// threads (Linux always) it holds the output lock throughout.
	rtPut: {
		{{refPutLinux, refPutLinuxBuffered}, {refPutLinux, refPutLinuxBuffered}},
		{{refPutWasi, refPutWasiBuffered}, {refPutWasiThreaded, refPutWasiThreadedBuffered}},
	},
	// hi%stat (path, field) is the size (field 0), the kind (1: 0 a
	// regular file, 1 a directory, 2 anything else) or the modification
	// time in nanoseconds (2) of path, read from a statx record (Linux)
	// or a filestat (WASI) in a scratch arena block released after; −errno
	// when the call fails, −EINVAL for another field.
	rtStat: bySystem(refStatLinux, refStatWasi),
	// hi%unlink (path, dir) removes the directory (dir ≠ 0) or the file
	// at path: 0 or −errno.
	rtUnlink: bySystem(refUnlinkLinux, refUnlinkWasi),
	// hi%readDir (fd) reads the open directory fd to its end: the names
	// but "." and "..", each followed by a NUL, in one string grown in
	// place at the arena top as readAll's, from getdents64 records (Linux)
	// or fd_readdir records from a cookie until a short read (WASI). A
	// failed read exits 77.
	rtReadDir: bySystem(refReadDirLinux, refReadDirWasi),
	// hi%args () is the command line, each argument followed by a NUL:
	// on Linux copied from the argument block the entry stored at
	// hi%argblock (argc, then argv), under WASI from args_get.
	rtArgs: bySystem(refArgsLinux, refArgsWasi),
	// hi%environ () is the environment, each entry followed by a NUL: on
	// Linux from envp after argv's NULL, under WASI from environ_get.
	rtEnviron: bySystem(refEnvironLinux, refEnvironWasi),
	// hi%clock (clock) is the time of clock 0 (realtime) or 1
	// (monotonic) in nanoseconds, or −errno: clock_gettime's seconds and
	// nanoseconds (Linux) or clock_time_get's nanoseconds (WASI).
	rtClock: bySystem(refClockLinux, refClockWasi),
	// hi%sleep (ns) suspends the thread for at least ns nanoseconds
	// when ns > 0: nanosleep again while interrupted (Linux), poll_oneoff
	// on one relative monotonic-clock subscription (WASI).
	rtSleep: bySystem(refSleepLinux, refSleepWasi),
}

const refWriteAll = `func "hi%writeAll" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  br "write_head"
block "write_head":
  phi v3 _ _ _ _ ["entry": v1, "io_error_ok": v6]
  phi v4 _ _ _ _ ["entry": v2, "io_error_ok": v7]
  if.gt v4 #0 "write" "written"
block "write":
  sys v5 _ _ _ _ @"write" (v0 v3 v4)
  if.gt v5 #0 "io_error_ok" "io_error_trap"
block "written":
  ret #0
block "io_error_ok":
  add v6 v3 v5 _ _
  sub v7 v4 v5 _ _
  br "write_head"
block "io_error_trap" cold:
  exit #77
`

const refFlush = `func "hi%flush" () -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  dataaddr v0 _ _ _ _ @"hi%stdout"
  load v1 v0 #0 _ _
  if.ne v1 #0 "pending" "flushed"
block "pending":
  add v2 v0 #8 _ _
  call v3 _ _ _ _ @"hi%writeAll" (#1 v2 v1)
  store _ v0 #0 #0 _
  br "flushed"
block "flushed":
  ret #0
`

const refWriteInt = `func "hi%writeInt" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  dataaddr v3 _ _ _ _ @"hi%digits"
  storeb _ v3 #31 #10 _
  br "digits"
block "digits":
  phi v4 _ _ _ _ ["entry": #31, "digits": v6]
  phi v5 _ _ _ _ ["entry": v1, "digits": v7]
  mod v8 v5 #10 _ _
  sub v9 #0 v8 _ _
  select.lt v10 v8 #0 v9 v8
  add v11 v10 #48 _ _
  sub v6 v4 #1 _ _
  storeb _ v3 v6 v11 _
  div v7 v5 #10 _ _
  if.ne v7 #0 "digits" "digits_done"
block "digits_done":
  sub v12 v6 #1 _ _
  select.lt v13 v1 #0 v12 v6
  storeb _ v3 v12 #45 _
  add v14 v3 v13 _ _
  add v15 v2 #31 _ _
  sub v16 v15 v13 _ _
  call v17 _ _ _ _ @"hi%out" (v0 v14 v16)
  ret #0
`

// refRuntimeFunction is the reference form of runtime function name for
// target's system; hi%outLocked is hi%out's form without threads under
// its own name.
func refRuntimeFunction(name string, layout *dataLayout, buffered bool, target Target) (Function, bool) {
	if fn, ok := refEvacFunction(name, layout); ok {
		return fn, true
	}
	form := name
	if name == rtOutLocked {
		form = rtOut
	}
	forms, ok := refRuntimeText[form]
	if !ok {
		return Function{}, false
	}
	system, threads, k := 0, 0, 0
	if wasiTarget(target) {
		system = 1
	}
	if linuxTarget(target) || layout.cpu.Has(FeatureThreads) {
		threads = 1
	}
	if buffered {
		k = 1
	}
	text := forms[system][threads][k]
	if name == rtOutLocked {
		text = strings.Replace(forms[system][0][k], `func "`+rtOut+`"`, `func "`+rtOutLocked+`"`, 1)
	}
	if strings.Contains(text, "$errnos") {
		text = strings.ReplaceAll(text, "$errnos", layout.rodata.stringSymbol(string(wasiErrnos[:])))
	}
	fn, err := ParseFunction(text)
	if err != nil {
		panic("backend: reference runtime function " + name + ": " + err.Error())
	}
	return *fn, true
}

const refWriteChar = `func "hi%writeChar" (int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  dataaddr v2 _ _ _ _ @"hi%char"
  if.lt v1 #128 "char1" "char_more"
block "char1":
  storeb _ v2 #0 v1 _
  call v3 _ _ _ _ @"hi%out" (v0 v2 #1)
  ret #0
block "char_more":
  if.lt v1 #2048 "char2" "char_more3"
block "char2":
  sar v4 v1 #6 _ _
  or v5 v4 #192 _ _
  storeb _ v2 #0 v5 _
  sar v6 v1 #0 _ _
  and v7 v6 #63 _ _
  or v8 v7 #128 _ _
  storeb _ v2 #1 v8 _
  call v9 _ _ _ _ @"hi%out" (v0 v2 #2)
  ret #0
block "char_more3":
  if.lt v1 #65536 "char3" "char4"
block "char3":
  sar v10 v1 #12 _ _
  or v11 v10 #224 _ _
  storeb _ v2 #0 v11 _
  sar v12 v1 #6 _ _
  and v13 v12 #63 _ _
  or v14 v13 #128 _ _
  storeb _ v2 #1 v14 _
  sar v15 v1 #0 _ _
  and v16 v15 #63 _ _
  or v17 v16 #128 _ _
  storeb _ v2 #2 v17 _
  call v18 _ _ _ _ @"hi%out" (v0 v2 #3)
  ret #0
block "char4":
  sar v19 v1 #18 _ _
  or v20 v19 #240 _ _
  storeb _ v2 #0 v20 _
  sar v21 v1 #12 _ _
  and v22 v21 #63 _ _
  or v23 v22 #128 _ _
  storeb _ v2 #1 v23 _
  sar v24 v1 #6 _ _
  and v25 v24 #63 _ _
  or v26 v25 #128 _ _
  storeb _ v2 #2 v26 _
  sar v27 v1 #0 _ _
  and v28 v27 #63 _ _
  or v29 v28 #128 _ _
  storeb _ v2 #3 v29 _
  call v30 _ _ _ _ @"hi%out" (v0 v2 #4)
  ret #0
`

const refOpenLinux = `func "hi%open" (int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  load v2 v0 #-1 _ _
  if.eq v1 #0 "open_open" "open_other"
block "open_open":
  sys v3 _ _ _ _ @"open" (v0 v2)
  ret v3
block "open_other":
  if.eq v1 #1 "open_create" "open_other1"
block "open_create":
  sys v4 _ _ _ _ @"create" (v0 v2)
  ret v4
block "open_other1":
  if.eq v1 #2 "open_append" "open_other2"
block "open_append":
  sys v5 _ _ _ _ @"append" (v0 v2)
  ret v5
block "open_other2":
  if.eq v1 #3 "open_opendir" "open_other3"
block "open_opendir":
  sys v6 _ _ _ _ @"opendir" (v0 v2)
  ret v6
block "open_other3":
  ret #-22
`

const refOpenWasi = `func "hi%open" (int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  load v2 v0 #-1 _ _
  if.eq v1 #0 "open_open" "open_other"
block "open_open":
  sys v3 _ _ _ _ @"open" (v0 v2)
  dataaddr v4 _ _ _ _ @"$errnos"
  sub v5 #0 v3 _ _
  select.lt v6 v3 #0 v5 #0
  select.gt v7 v6 #76 #29 v6
  loadb v8 v4 v7 _ _
  sub v9 #0 v8 _ _
  select.lt v10 v3 #0 v9 v3
  ret v10
block "open_other":
  if.eq v1 #1 "open_create" "open_other1"
block "open_create":
  sys v11 _ _ _ _ @"create" (v0 v2)
  dataaddr v12 _ _ _ _ @"$errnos"
  sub v13 #0 v11 _ _
  select.lt v14 v11 #0 v13 #0
  select.gt v15 v14 #76 #29 v14
  loadb v16 v12 v15 _ _
  sub v17 #0 v16 _ _
  select.lt v18 v11 #0 v17 v11
  ret v18
block "open_other1":
  if.eq v1 #2 "open_append" "open_other2"
block "open_append":
  sys v19 _ _ _ _ @"append" (v0 v2)
  dataaddr v20 _ _ _ _ @"$errnos"
  sub v21 #0 v19 _ _
  select.lt v22 v19 #0 v21 #0
  select.gt v23 v22 #76 #29 v22
  loadb v24 v20 v23 _ _
  sub v25 #0 v24 _ _
  select.lt v26 v19 #0 v25 v19
  ret v26
block "open_other2":
  if.eq v1 #3 "open_opendir" "open_other3"
block "open_opendir":
  sys v27 _ _ _ _ @"opendir" (v0 v2)
  dataaddr v28 _ _ _ _ @"$errnos"
  sub v29 #0 v27 _ _
  select.lt v30 v27 #0 v29 #0
  select.gt v31 v30 #76 #29 v30
  loadb v32 v28 v31 _ _
  sub v33 #0 v32 _ _
  select.lt v34 v27 #0 v33 v27
  ret v34
block "open_other3":
  ret #-22
`

const refPutWasi = `func "hi%put" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  br "put_head"
block "put_head":
  phi v3 _ _ _ _ ["entry": v1, "put_more": v13]
  phi v4 _ _ _ _ ["entry": v2, "put_more": v14]
  if.gt v4 #0 "put_write" "put_done"
block "put_write":
  sys v5 _ _ _ _ @"write" (v0 v3 v4)
  dataaddr v6 _ _ _ _ @"$errnos"
  sub v7 #0 v5 _ _
  select.lt v8 v5 #0 v7 #0
  select.gt v9 v8 #76 #29 v8
  loadb v10 v6 v9 _ _
  sub v11 #0 v10 _ _
  select.lt v12 v5 #0 v11 v5
  if.lt v12 #0 "put_failed" "put_wrote"
block "put_done":
  ret #0
block "put_failed":
  ret v12
block "put_wrote":
  if.eq v12 #0 "put_stuck" "put_more"
block "put_stuck":
  ret #-5
block "put_more":
  add v13 v3 v12 _ _
  sub v14 v4 v12 _ _
  br "put_head"
`

const refPutWasiBuffered = `func "hi%put" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  if.eq v0 #1 "put_flush" "put"
block "put_flush":
  call v3 _ _ _ _ @"hi%flush"
  br "put"
block "put":
  br "put_head"
block "put_head":
  phi v4 _ _ _ _ ["put": v1, "put_more": v14]
  phi v5 _ _ _ _ ["put": v2, "put_more": v15]
  if.gt v5 #0 "put_write" "put_done"
block "put_write":
  sys v6 _ _ _ _ @"write" (v0 v4 v5)
  dataaddr v7 _ _ _ _ @"$errnos"
  sub v8 #0 v6 _ _
  select.lt v9 v6 #0 v8 #0
  select.gt v10 v9 #76 #29 v9
  loadb v11 v7 v10 _ _
  sub v12 #0 v11 _ _
  select.lt v13 v6 #0 v12 v6
  if.lt v13 #0 "put_failed" "put_wrote"
block "put_done":
  ret #0
block "put_failed":
  ret v13
block "put_wrote":
  if.eq v13 #0 "put_stuck" "put_more"
block "put_stuck":
  ret #-5
block "put_more":
  add v14 v4 v13 _ _
  sub v15 v5 v13 _ _
  br "put_head"
`

const refStatLinux = `func "hi%stat" (int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  heapmark v2 _ _ _ _
  alloc v3 #32 _ _ _
  load v4 v0 #-1 _ _
  sys v5 _ _ _ _ @"statx" (v0 v4 v3)
  if.lt v5 #0 "stat_failed" "stat_ok"
block "stat_failed":
  heapreset _ v2 _ _ _
  ret v5
block "stat_ok":
  load v6 v3 #3 _ _
  sar v7 v6 #32 _ _
  and v8 v7 #61440 _ _
  load v9 v3 #5 _ _
  load v10 v3 #15 _ _
  and v11 v10 #4294967295 _ _
  load v12 v3 #14 _ _
  mul v13 v12 #1000000000 _ _
  add v14 v13 v11 _ _
  select.eq v15 v8 #16384 #1 #2
  select.eq v16 v8 #32768 #0 v15
  heapreset _ v2 _ _ _
  select.eq v17 v1 #2 v14 #-22
  select.eq v18 v1 #1 v16 v17
  select.eq v19 v1 #0 v9 v18
  ret v19
`

const refStatWasi = `func "hi%stat" (int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  heapmark v2 _ _ _ _
  alloc v3 #32 _ _ _
  load v4 v0 #-1 _ _
  sys v5 _ _ _ _ @"path_filestat_get" (v0 v4 v3)
  dataaddr v6 _ _ _ _ @"$errnos"
  sub v7 #0 v5 _ _
  select.lt v8 v5 #0 v7 #0
  select.gt v9 v8 #76 #29 v8
  loadb v10 v6 v9 _ _
  sub v11 #0 v10 _ _
  select.lt v12 v5 #0 v11 v5
  if.lt v12 #0 "stat_failed" "stat_ok"
block "stat_failed":
  heapreset _ v2 _ _ _
  ret v12
block "stat_ok":
  load v13 v3 #4 _ _
  load v14 v3 #6 _ _
  loadb v15 v3 #16 _ _
  select.eq v16 v15 #3 #1 #2
  select.eq v17 v15 #4 #0 v16
  heapreset _ v2 _ _ _
  select.eq v18 v1 #2 v14 #-22
  select.eq v19 v1 #1 v17 v18
  select.eq v20 v1 #0 v13 v19
  ret v20
`

const refUnlinkLinux = `func "hi%unlink" (int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  load v2 v0 #-1 _ _
  if.ne v1 #0 "rmdir" "unlink"
block "rmdir":
  sys v3 _ _ _ _ @"rmdir" (v0 v2)
  ret v3
block "unlink":
  sys v4 _ _ _ _ @"unlink" (v0 v2)
  ret v4
`

const refUnlinkWasi = `func "hi%unlink" (int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  load v2 v0 #-1 _ _
  if.ne v1 #0 "rmdir" "unlink"
block "rmdir":
  sys v3 _ _ _ _ @"rmdir" (v0 v2)
  dataaddr v4 _ _ _ _ @"$errnos"
  sub v5 #0 v3 _ _
  select.lt v6 v3 #0 v5 #0
  select.gt v7 v6 #76 #29 v6
  loadb v8 v4 v7 _ _
  sub v9 #0 v8 _ _
  select.lt v10 v3 #0 v9 v3
  ret v10
block "unlink":
  sys v11 _ _ _ _ @"unlink" (v0 v2)
  dataaddr v12 _ _ _ _ @"$errnos"
  sub v13 #0 v11 _ _
  select.lt v14 v11 #0 v13 #0
  select.gt v15 v14 #76 #29 v14
  loadb v16 v12 v15 _ _
  sub v17 #0 v16 _ _
  select.lt v18 v11 #0 v17 v11
  ret v18
`

const refReadDirLinux = `func "hi%readDir" (int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  alloc v1 #513 _ _ _
  alloc v2 #8193 _ _ _
  add v3 v2 #8 _ _
  br "dir_batch"
block "dir_batch":
  phi v4 _ _ _ _ ["entry": #0, "dir_batch_done": v9]
  phi v5 _ _ _ _ ["entry": #65535, "dir_batch_done": v10]
  phi v6 _ _ _ _ ["entry": #0, "dir_batch_done": v11]
  sys v7 _ _ _ _ @"getdents" (v0 v1 #4096)
  if.ge v7 #0 "io_error_ok" "io_error_trap"
block "io_error_ok":
  if.gt v7 #0 "dir_parse" "dir_end"
block "io_error_trap" cold:
  exit #77
block "dir_parse":
  br "dir_entry"
block "dir_end":
  add v52 v1 #8 _ _
  store _ v1 #0 v4 _
  br "loop_head1"
block "dir_entry":
  phi v8 _ _ _ _ ["dir_parse": #0, "dir_dots": v20]
  phi v9 _ _ _ _ ["dir_parse": v4, "dir_dots": v50]
  phi v10 _ _ _ _ ["dir_parse": v5, "dir_dots": v51]
  phi v11 _ _ _ _ ["dir_parse": v6, "dir_dots": v11]
  add v12 v8 #19 _ _
  if.le v12 v7 "dir_record" "dir_batch_done"
block "dir_record":
  add v13 v8 #16 _ _
  add v15 v13 #0 _ _
  loadb v14 v1 v15 _ _
  add v17 v13 #1 _ _
  loadb v16 v1 v17 _ _
  shl v18 v16 #8 _ _
  or v19 v14 v18 _ _
  add v20 v8 v19 _ _
  add v21 v1 v8 _ _
  add v22 v21 #19 _ _
  br "strlen"
block "dir_batch_done":
  br "dir_batch"
block "strlen":
  phi v23 _ _ _ _ ["dir_record": #0, "strlen_more": v25]
  loadb v24 v22 v23 _ _
  if.ne v24 #0 "strlen_more" "strlen_done"
block "strlen_more":
  add v25 v23 #1 _ _
  br "strlen"
block "strlen_done":
  loadb v26 v22 #0 _ _
  loadb v27 v22 #1 _ _
  seteq v28 v26 #46 _ _
  seteq v29 v27 #46 _ _
  seteq v30 v23 #1 _ _
  and v31 v30 v28 _ _
  seteq v32 v23 #2 _ _
  and v33 v28 v29 _ _
  and v34 v32 v33 _ _
  or v35 v31 v34 _ _
  if.ne v35 #0 "dir_dots" "dir_keep"
block "dir_dots":
  phi v51 _ _ _ _ ["strlen_done": v10, "loop_exit": v42]
  phi v50 _ _ _ _ ["strlen_done": v9, "loop_exit": v49]
  br "dir_entry"
block "dir_keep":
  add v36 v23 #1 _ _
  sub v37 v10 v9 _ _
  if.ge v37 v36 "dir_room" "dir_grow"
block "dir_room":
  phi v42 _ _ _ _ ["dir_keep": v10, "dir_grow_ok": v41]
  br "loop_head"
block "dir_grow":
  alloc v38 #8192 _ _ _
  add v39 v3 v10 _ _
  add v40 v39 #1 _ _
  if.eq v38 v40 "dir_grow_ok" "dir_grow_trap"
block "dir_grow_ok":
  add v41 v10 #65536 _ _
  br "dir_room"
block "dir_grow_trap" cold:
  exit #71
block "loop_head":
  phi v43 _ _ _ _ ["dir_room": #0, "loop_body": v44]
  if.lt v43 v23 "loop_body" "loop_exit"
block "loop_body":
  add v45 #0 v43 _ _
  loadb v46 v22 v45 _ _
  add v47 v9 v43 _ _
  storeb _ v3 v47 v46 _
  add v44 v43 #1 _ _
  br "loop_head"
block "loop_exit":
  add v48 v9 v23 _ _
  storeb _ v3 v48 #0 _
  add v49 v48 #1 _ _
  br "dir_dots"
block "loop_head1":
  phi v53 _ _ _ _ ["dir_end": #0, "loop_body1": v54]
  if.lt v53 v4 "loop_body1" "loop_exit1"
block "loop_body1":
  add v55 #0 v53 _ _
  loadb v56 v3 v55 _ _
  add v57 #0 v53 _ _
  storeb _ v52 v57 v56 _
  add v54 v53 #1 _ _
  br "loop_head1"
block "loop_exit1":
  storeb _ v52 v4 #0 _
  add v60 v4 #8 _ _
  sar v61 v60 #3 _ _
  shl v58 v61 #3 _ _
  add v59 v52 v58 _ _
  heapreset _ v59 _ _ _
  ret v52
`

const refReadDirWasi = `func "hi%readDir" (int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  alloc v1 #513 _ _ _
  alloc v2 #8193 _ _ _
  add v3 v2 #8 _ _
  br "dir_batch"
block "dir_batch":
  phi v4 _ _ _ _ ["entry": #0, "dir_more": v12]
  phi v5 _ _ _ _ ["entry": #65535, "dir_more": v13]
  phi v6 _ _ _ _ ["entry": #0, "dir_more": v14]
  add v7 v1 #4096 _ _
  sys v8 _ _ _ _ @"fd_readdir" (v0 v1 #4096 v6 v7)
  if.eq v8 #0 "io_error_ok" "io_error_trap"
block "io_error_ok":
  load v9 v1 #512 _ _
  and v10 v9 #4294967295 _ _
  if.gt v10 #0 "dir_parse" "dir_end"
block "io_error_trap" cold:
  exit #77
block "dir_parse":
  br "dir_entry"
block "dir_end":
  phi v91 _ _ _ _ ["io_error_ok": v4, "dir_last": v12]
  add v92 v1 #8 _ _
  store _ v1 #0 v91 _
  br "loop_head1"
block "dir_entry":
  phi v11 _ _ _ _ ["dir_parse": #0, "dir_dots": v32]
  phi v12 _ _ _ _ ["dir_parse": v4, "dir_dots": v89]
  phi v13 _ _ _ _ ["dir_parse": v5, "dir_dots": v90]
  phi v14 _ _ _ _ ["dir_parse": v6, "dir_dots": v62]
  add v15 v11 #24 _ _
  if.le v15 v10 "dir_record" "dir_batch_done"
block "dir_record":
  add v16 v11 #16 _ _
  add v18 v16 #0 _ _
  loadb v17 v1 v18 _ _
  add v20 v16 #1 _ _
  loadb v19 v1 v20 _ _
  shl v21 v19 #8 _ _
  or v22 v17 v21 _ _
  add v24 v16 #2 _ _
  loadb v23 v1 v24 _ _
  shl v25 v23 #16 _ _
  or v26 v22 v25 _ _
  add v28 v16 #3 _ _
  loadb v27 v1 v28 _ _
  shl v29 v27 #24 _ _
  or v30 v26 v29 _ _
  add v31 v11 #24 _ _
  add v32 v31 v30 _ _
  if.le v32 v10 "dir_name" "dir_name_cut"
block "dir_batch_done":
  if.eq v10 #4096 "dir_more" "dir_last"
block "dir_name":
  add v34 v11 #0 _ _
  loadb v33 v1 v34 _ _
  add v36 v11 #1 _ _
  loadb v35 v1 v36 _ _
  shl v37 v35 #8 _ _
  or v38 v33 v37 _ _
  add v40 v11 #2 _ _
  loadb v39 v1 v40 _ _
  shl v41 v39 #16 _ _
  or v42 v38 v41 _ _
  add v44 v11 #3 _ _
  loadb v43 v1 v44 _ _
  shl v45 v43 #24 _ _
  or v46 v42 v45 _ _
  add v48 v11 #4 _ _
  loadb v47 v1 v48 _ _
  shl v49 v47 #32 _ _
  or v50 v46 v49 _ _
  add v52 v11 #5 _ _
  loadb v51 v1 v52 _ _
  shl v53 v51 #40 _ _
  or v54 v50 v53 _ _
  add v56 v11 #6 _ _
  loadb v55 v1 v56 _ _
  shl v57 v55 #48 _ _
  or v58 v54 v57 _ _
  add v60 v11 #7 _ _
  loadb v59 v1 v60 _ _
  shl v61 v59 #56 _ _
  or v62 v58 v61 _ _
  add v63 v1 v11 _ _
  add v64 v63 #24 _ _
  loadb v65 v64 #0 _ _
  loadb v66 v64 #1 _ _
  seteq v67 v65 #46 _ _
  seteq v68 v66 #46 _ _
  seteq v69 v30 #1 _ _
  and v70 v69 v67 _ _
  seteq v71 v30 #2 _ _
  and v72 v67 v68 _ _
  and v73 v71 v72 _ _
  or v74 v70 v73 _ _
  if.ne v74 #0 "dir_dots" "dir_keep"
block "dir_name_cut":
  br "dir_batch_done"
block "dir_dots":
  phi v90 _ _ _ _ ["dir_name": v13, "loop_exit": v81]
  phi v89 _ _ _ _ ["dir_name": v12, "loop_exit": v88]
  br "dir_entry"
block "dir_keep":
  add v75 v30 #1 _ _
  sub v76 v13 v12 _ _
  if.ge v76 v75 "dir_room" "dir_grow"
block "dir_room":
  phi v81 _ _ _ _ ["dir_keep": v13, "dir_grow_ok": v80]
  br "loop_head"
block "dir_grow":
  alloc v77 #8192 _ _ _
  add v78 v3 v13 _ _
  add v79 v78 #1 _ _
  if.eq v77 v79 "dir_grow_ok" "dir_grow_trap"
block "dir_grow_ok":
  add v80 v13 #65536 _ _
  br "dir_room"
block "dir_grow_trap" cold:
  exit #71
block "loop_head":
  phi v82 _ _ _ _ ["dir_room": #0, "loop_body": v83]
  if.lt v82 v30 "loop_body" "loop_exit"
block "loop_body":
  add v84 #0 v82 _ _
  loadb v85 v64 v84 _ _
  add v86 v12 v82 _ _
  storeb _ v3 v86 v85 _
  add v83 v82 #1 _ _
  br "loop_head"
block "loop_exit":
  add v87 v12 v30 _ _
  storeb _ v3 v87 #0 _
  add v88 v87 #1 _ _
  br "dir_dots"
block "dir_more":
  br "dir_batch"
block "dir_last":
  br "dir_end"
block "loop_head1":
  phi v93 _ _ _ _ ["dir_end": #0, "loop_body1": v94]
  if.lt v93 v91 "loop_body1" "loop_exit1"
block "loop_body1":
  add v95 #0 v93 _ _
  loadb v96 v3 v95 _ _
  add v97 #0 v93 _ _
  storeb _ v92 v97 v96 _
  add v94 v93 #1 _ _
  br "loop_head1"
block "loop_exit1":
  storeb _ v92 v91 #0 _
  add v100 v91 #8 _ _
  sar v101 v100 #3 _ _
  shl v98 v101 #3 _ _
  add v99 v92 v98 _ _
  heapreset _ v99 _ _ _
  ret v92
`

const refArgsLinux = `func "hi%args" () -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  dataaddr v0 _ _ _ _ @"hi%argblock"
  load v1 v0 #0 _ _
  load v2 v1 #0 _ _
  br "fold_head"
block "fold_head":
  phi v3 _ _ _ _ ["entry": #0, "strlen_done": v5]
  phi v4 _ _ _ _ ["entry": #0, "strlen_done": v12]
  if.lt v3 v2 "fold_body" "fold_exit"
block "fold_body":
  add v7 #1 v3 _ _
  load v6 v1 v7 _ _
  br "strlen"
block "fold_exit":
  add v13 v4 #8 _ _
  sar v14 v13 #3 _ _
  add v15 v14 #1 _ _
  alloc v16 v15 _ _ _
  store _ v16 #0 v4 _
  add v17 v16 #8 _ _
  store _ v16 v14 #0 _
  br "fold_head1"
block "strlen":
  phi v8 _ _ _ _ ["fold_body": #0, "strlen_more": v10]
  loadb v9 v6 v8 _ _
  if.ne v9 #0 "strlen_more" "strlen_done"
block "strlen_more":
  add v10 v8 #1 _ _
  br "strlen"
block "strlen_done":
  add v11 v8 #1 _ _
  add v12 v4 v11 _ _
  add v5 v3 #1 _ _
  br "fold_head"
block "fold_head1":
  phi v18 _ _ _ _ ["fold_exit": #0, "loop_exit": v20]
  phi v19 _ _ _ _ ["fold_exit": #0, "loop_exit": v32]
  if.lt v18 v2 "fold_body1" "fold_exit1"
block "fold_body1":
  add v22 #1 v18 _ _
  load v21 v1 v22 _ _
  br "strlen1"
block "fold_exit1":
  ret v17
block "strlen1":
  phi v23 _ _ _ _ ["fold_body1": #0, "strlen_more1": v25]
  loadb v24 v21 v23 _ _
  if.ne v24 #0 "strlen_more1" "strlen_done1"
block "strlen_more1":
  add v25 v23 #1 _ _
  br "strlen1"
block "strlen_done1":
  br "loop_head"
block "loop_head":
  phi v26 _ _ _ _ ["strlen_done1": #0, "loop_body": v27]
  if.lt v26 v23 "loop_body" "loop_exit"
block "loop_body":
  add v28 #0 v26 _ _
  loadb v29 v21 v28 _ _
  add v30 v19 v26 _ _
  storeb _ v17 v30 v29 _
  add v27 v26 #1 _ _
  br "loop_head"
block "loop_exit":
  add v31 v19 v23 _ _
  storeb _ v17 v31 #0 _
  add v32 v31 #1 _ _
  add v20 v18 #1 _ _
  br "fold_head1"
`

const refArgsWasi = `func "hi%args" () -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  heapmark v0 _ _ _ _
  alloc v1 #1 _ _ _
  store _ v1 #0 #0 _
  add v3 v1 #4 _ _
  sys v2 _ _ _ _ @"args_sizes_get" (v1 v3)
  load v4 v1 #0 _ _
  and v5 v4 #4294967295 _ _
  sar v6 v4 #32 _ _
  and v7 v6 #4294967295 _ _
  heapreset _ v0 _ _ _
  add v8 v7 #8 _ _
  sar v9 v8 #3 _ _
  add v10 v9 #1 _ _
  alloc v11 v10 _ _ _
  store _ v11 #0 v7 _
  add v12 v11 #8 _ _
  store _ v11 v9 #0 _
  heapmark v14 _ _ _ _
  sar v15 v5 #1 _ _
  add v16 v15 #1 _ _
  alloc v13 v16 _ _ _
  shl v18 v5 #2 _ _
  sys v17 _ _ _ _ @"args_get" (v13 v12 v18 v7)
  heapreset _ v14 _ _ _
  ret v12
`

const refEnvironLinux = `func "hi%environ" () -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  dataaddr v0 _ _ _ _ @"hi%argblock"
  load v1 v0 #0 _ _
  load v2 v1 #0 _ _
  add v3 v2 #2 _ _
  br "env_count"
block "env_count":
  phi v4 _ _ _ _ ["entry": #0, "env_more": v7]
  add v5 v3 v4 _ _
  load v6 v1 v5 _ _
  if.ne v6 #0 "env_more" "env_counted"
block "env_more":
  add v7 v4 #1 _ _
  br "env_count"
block "env_counted":
  br "fold_head"
block "fold_head":
  phi v8 _ _ _ _ ["env_counted": #0, "strlen_done": v10]
  phi v9 _ _ _ _ ["env_counted": #0, "strlen_done": v17]
  if.lt v8 v4 "fold_body" "fold_exit"
block "fold_body":
  add v12 v3 v8 _ _
  load v11 v1 v12 _ _
  br "strlen"
block "fold_exit":
  add v18 v9 #8 _ _
  sar v19 v18 #3 _ _
  add v20 v19 #1 _ _
  alloc v21 v20 _ _ _
  store _ v21 #0 v9 _
  add v22 v21 #8 _ _
  store _ v21 v19 #0 _
  br "fold_head1"
block "strlen":
  phi v13 _ _ _ _ ["fold_body": #0, "strlen_more": v15]
  loadb v14 v11 v13 _ _
  if.ne v14 #0 "strlen_more" "strlen_done"
block "strlen_more":
  add v15 v13 #1 _ _
  br "strlen"
block "strlen_done":
  add v16 v13 #1 _ _
  add v17 v9 v16 _ _
  add v10 v8 #1 _ _
  br "fold_head"
block "fold_head1":
  phi v23 _ _ _ _ ["fold_exit": #0, "loop_exit": v25]
  phi v24 _ _ _ _ ["fold_exit": #0, "loop_exit": v37]
  if.lt v23 v4 "fold_body1" "fold_exit1"
block "fold_body1":
  add v27 v3 v23 _ _
  load v26 v1 v27 _ _
  br "strlen1"
block "fold_exit1":
  ret v22
block "strlen1":
  phi v28 _ _ _ _ ["fold_body1": #0, "strlen_more1": v30]
  loadb v29 v26 v28 _ _
  if.ne v29 #0 "strlen_more1" "strlen_done1"
block "strlen_more1":
  add v30 v28 #1 _ _
  br "strlen1"
block "strlen_done1":
  br "loop_head"
block "loop_head":
  phi v31 _ _ _ _ ["strlen_done1": #0, "loop_body": v32]
  if.lt v31 v28 "loop_body" "loop_exit"
block "loop_body":
  add v33 #0 v31 _ _
  loadb v34 v26 v33 _ _
  add v35 v24 v31 _ _
  storeb _ v22 v35 v34 _
  add v32 v31 #1 _ _
  br "loop_head"
block "loop_exit":
  add v36 v24 v28 _ _
  storeb _ v22 v36 #0 _
  add v37 v36 #1 _ _
  add v25 v23 #1 _ _
  br "fold_head1"
`

const refEnvironWasi = `func "hi%environ" () -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  heapmark v0 _ _ _ _
  alloc v1 #1 _ _ _
  store _ v1 #0 #0 _
  add v3 v1 #4 _ _
  sys v2 _ _ _ _ @"environ_sizes_get" (v1 v3)
  load v4 v1 #0 _ _
  and v5 v4 #4294967295 _ _
  sar v6 v4 #32 _ _
  and v7 v6 #4294967295 _ _
  heapreset _ v0 _ _ _
  add v8 v7 #8 _ _
  sar v9 v8 #3 _ _
  add v10 v9 #1 _ _
  alloc v11 v10 _ _ _
  store _ v11 #0 v7 _
  add v12 v11 #8 _ _
  store _ v11 v9 #0 _
  heapmark v14 _ _ _ _
  sar v15 v5 #1 _ _
  add v16 v15 #1 _ _
  alloc v13 v16 _ _ _
  shl v18 v5 #2 _ _
  sys v17 _ _ _ _ @"environ_get" (v13 v12 v18 v7)
  heapreset _ v14 _ _ _
  ret v12
`

const refClockLinux = `func "hi%clock" (int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  heapmark v1 _ _ _ _
  alloc v2 #2 _ _ _
  sys v3 _ _ _ _ @"clock_gettime" (v0 v2)
  if.lt v3 #0 "clock_failed" "clock_ok"
block "clock_failed":
  heapreset _ v1 _ _ _
  ret v3
block "clock_ok":
  load v4 v2 #0 _ _
  load v5 v2 #1 _ _
  mul v6 v4 #1000000000 _ _
  add v7 v6 v5 _ _
  heapreset _ v1 _ _ _
  ret v7
`

const refClockWasi = `func "hi%clock" (int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  heapmark v1 _ _ _ _
  alloc v2 #2 _ _ _
  sys v3 _ _ _ _ @"clock_time_get" (v0 v2)
  dataaddr v4 _ _ _ _ @"$errnos"
  sub v5 #0 v3 _ _
  select.lt v6 v3 #0 v5 #0
  select.gt v7 v6 #76 #29 v6
  loadb v8 v4 v7 _ _
  sub v9 #0 v8 _ _
  select.lt v10 v3 #0 v9 v3
  if.lt v10 #0 "clock_failed" "clock_ok"
block "clock_failed":
  heapreset _ v1 _ _ _
  ret v10
block "clock_ok":
  load v11 v2 #0 _ _
  heapreset _ v1 _ _ _
  ret v11
`

const refSleepLinux = `func "hi%sleep" (int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  if.gt v0 #0 "sleep" "no_sleep"
block "sleep":
  heapmark v1 _ _ _ _
  alloc v2 #2 _ _ _
  div v3 v0 #1000000000 _ _
  store _ v2 #0 v3 _
  mod v4 v0 #1000000000 _ _
  store _ v2 #1 v4 _
  br "nanosleep"
block "no_sleep":
  ret #0
block "nanosleep":
  sys v5 _ _ _ _ @"nanosleep" (v2)
  if.eq v5 #-4 "nanosleep" "slept"
block "slept":
  heapreset _ v1 _ _ _
  ret #0
`

const refSleepWasi = `func "hi%sleep" (int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  if.gt v0 #0 "sleep" "no_sleep"
block "sleep":
  heapmark v1 _ _ _ _
  alloc v2 #11 _ _ _
  store _ v2 #0 #0 _
  store _ v2 #1 #0 _
  store _ v2 #2 #1 _
  store _ v2 #3 v0 _
  store _ v2 #4 #0 _
  store _ v2 #5 #0 _
  add v4 v2 #48 _ _
  add v5 v2 #80 _ _
  sys v3 _ _ _ _ @"poll_oneoff" (v2 v4 v5)
  heapreset _ v1 _ _ _
  ret #0
block "no_sleep":
  ret #0
`

// The evacuation runtime functions (evacuate.go) are generated per layout:
// their reference forms are written here as MIR text from the layout.
//
// hi%region%K (v, mark): top is the arena pointer; the bitmap of
// nb = (top − mark + 511) >> 9 words, zeroed, and the result slot after it
// are allocated; base is the arena pointer after them and delta = base −
// mark; hi%evac%K (v, slot, mark, bitmap, delta) stores v's copy at slot;
// the words from base to the arena pointer are moved to mark, one by one
// upwards, and the arena pointer is set past them; the result is the slot.
//
// hi%evac%K (v, slot, lo, bm, delta), K not a sentinel option, loops over
// (cur, at), from (v, slot): blk = cur − the layout's offset; blk < lo or
// blk ≥ bm stores cur at at; a set bit (blk − lo) >> 3 of the bitmap stores
// blk's first word at at; otherwise the bit is set, the block is copied
// to fresh words (a data block: tag word then fields; an array: its
// length word and elements; a string: its length word and ⌈(n+1)/8⌉
// words; a matrix: rows, columns and rows·columns words), the copy's
// value address minus delta is stored in blk's first word and at at, and
// each field or element of an address layout is copied by its copier into
// its place in the copy — but a data block's last field of layout K,
// which the next round copies (cur, at = that field, its place). A
// sentinel option's copier stores the sentinel at the slot and copies
// anything else as its payload.

// refEvacFunction is the reference form of the evacuation runtime
// function name; ok is false for another name.
func refEvacFunction(name string, l *dataLayout) (Function, bool) {
	var text string
	switch {
	case strings.HasPrefix(name, rtRegionPrefix):
		s := l.evac[strings.TrimPrefix(name, rtRegionPrefix)]
		if s == nil || s.kind == evacWord {
			return Function{}, false
		}
		text = refRegionEvacuation(name, s)
	case strings.HasPrefix(name, rtEvacPrefix):
		s := l.evac[strings.TrimPrefix(name, rtEvacPrefix)]
		if s == nil || s.kind == evacWord {
			return Function{}, false
		}
		text = refEvacCopier(name, s)
	default:
		return Function{}, false
	}
	fn, err := ParseFunction(text)
	if err != nil {
		panic("backend: reference runtime function " + name + ": " + err.Error())
	}
	return *fn, true
}

// refMIR writes MIR text: registers numbered in order, blocks listed in
// the order they are named.
type refMIR struct {
	regs   int
	order  []string
	blocks map[string][]string
	cur    string
	used   map[string]int
}

func newRefMIR(params int) *refMIR {
	m := &refMIR{blocks: map[string][]string{}, used: map[string]int{}}
	m.cur = m.block("entry")
	for i := range params {
		m.line("param %s _ #%d _ _", m.reg(), i)
	}
	return m
}

func (m *refMIR) reg() string {
	m.regs++
	return "v" + strconv.Itoa(m.regs-1)
}

// block names a new block label, label1, label2, … in turn.
func (m *refMIR) block(label string) string {
	name := label
	if n := m.used[label]; n > 0 {
		name = label + strconv.Itoa(n)
	}
	m.used[label]++
	m.order = append(m.order, name)
	m.blocks[name] = nil
	return name
}

func (m *refMIR) line(format string, args ...any) {
	m.blocks[m.cur] = append(m.blocks[m.cur], "  "+fmt.Sprintf(format, args...))
}

// op appends dst = op a b and returns dst.
func (m *refMIR) op(op, a, b string) string {
	d := m.reg()
	m.line("%s %s %s %s _ _", op, d, a, b)
	return d
}

func (m *refMIR) text(name string, params int) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "func %q (%s) -> int\n", name, strings.Repeat("int, ", params-1)+"int")
	sb.WriteString("facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0\n")
	for _, b := range m.order {
		fmt.Fprintf(&sb, "block %q:\n", b)
		for _, l := range m.blocks[b] {
			sb.WriteString(l)
			sb.WriteByte('\n')
		}
	}
	return sb.String()
}

// loop writes for k in [0, n): body(k): a head block testing k < n, the
// body, and an exit block it continues in.
func (m *refMIR) loop(n string, body func(k string)) {
	head, bodyBlock, exit := m.block("loop_head"), m.block("loop_body"), m.block("loop_exit")
	k, next := m.reg(), m.reg()
	m.line("br %q", head)
	pre := m.cur
	m.cur = head
	m.line("phi %s _ _ _ _ [%q: #0, %q: %s]", k, pre, "", next)
	at := len(m.blocks[head]) - 1
	m.line("if.lt %s %s %q %q", k, n, bodyBlock, exit)
	m.cur = bodyBlock
	body(k)
	m.line("add %s %s #1 _ _", next, k)
	m.line("br %q", head)
	m.blocks[head][at] = fmt.Sprintf("  phi %s _ _ _ _ [%q: #0, %q: %s]", k, pre, m.cur, next)
	m.cur = exit
}

func refRegionEvacuation(name string, s *evacShape) string {
	m := newRefMIR(2)
	v, lo := "v0", "v1"
	top := m.reg()
	m.line("heapmark %s _ _ _ _", top)
	span := m.op("sub", top, lo)
	round := m.op("add", span, "#511")
	nb := m.op("sar", round, "#9")
	words := m.op("add", nb, "#1")
	bm := m.reg()
	m.line("alloc %s %s _ _ _", bm, words)
	m.loop(nb, func(k string) { m.line("store _ %s %s #0 _", bm, k) })
	off := m.op("shl", nb, "#3")
	slot := m.op("add", bm, off)
	base := m.reg()
	m.line("heapmark %s _ _ _ _", base)
	delta := m.op("sub", base, lo)
	m.line("call %s _ _ _ _ @%q (%s %s %s %s %s)", m.reg(), rtEvacPrefix+s.key, v, slot, lo, bm, delta)
	r := m.reg()
	m.line("load %s %s #0 _ _", r, slot)
	end := m.reg()
	m.line("heapmark %s _ _ _ _", end)
	moved := m.op("sub", end, base)
	n := m.op("sar", moved, "#3")
	m.loop(n, func(k string) {
		x := m.reg()
		m.line("load %s %s %s _ _", x, base, k)
		m.line("store _ %s %s %s _", lo, k, x)
	})
	newTop := m.op("add", lo, moved)
	m.line("heapreset _ %s _ _ _", newTop)
	m.line("ret %s", r)
	return m.text(name, 2)
}

func refEvacCopier(name string, s *evacShape) string {
	m := newRefMIR(5)
	v, slot, lo, bm, delta := "v0", "v1", "v2", "v3", "v4"
	call := func(f *evacShape, y, at string) {
		m.line("call %s _ _ _ _ @%q (%s %s %s %s %s)", m.reg(), rtEvacPrefix+f.key, y, at, lo, bm, delta)
	}
	if s.kind == evacSentinel {
		keep, payload := m.block("evac_keep"), m.block("evac_payload")
		m.line("if.eq %s #%d %q %q", v, int64(s.sentinel), keep, payload)
		m.cur = keep
		m.line("store _ %s #0 %s _", slot, v)
		m.line("ret #0")
		m.cur = payload
		call(s.elem, v, slot)
		m.line("ret #0")
		return m.text(name, 5)
	}
	loop := m.block("evac_loop")
	m.line("br %q", loop)
	m.cur = loop
	cur, at := m.reg(), m.reg()
	var curArgs, atArgs []string
	curArgs = append(curArgs, fmt.Sprintf("%q: %s", "entry", v))
	atArgs = append(atArgs, fmt.Sprintf("%q: %s", "entry", slot))
	m.line("")
	m.line("")
	blk := cur
	if off := s.offset(); off != 0 {
		blk = m.op("sub", cur, "#"+strconv.FormatUint(off, 10))
	}
	keep, above := m.block("evac_keep"), m.block("evac_above")
	m.line("if.lt %s %s %q %q", blk, lo, keep, above)
	m.cur = above
	inside := m.block("evac_inside")
	m.line("if.ge %s %s %q %q", blk, bm, keep, inside)
	m.cur = inside
	index := m.op("sub", blk, lo)
	w := m.op("sar", index, "#3")
	wi := m.op("sar", w, "#6")
	wb := m.op("shl", wi, "#3")
	wa := m.op("add", bm, wb)
	bn := m.op("and", w, "#63")
	bit := m.op("shl", "#1", bn)
	word := m.reg()
	m.line("load %s %s #0 _ _", word, wa)
	seen := m.op("and", word, bit)
	forward, copied := m.block("evac_forward"), m.block("evac_copy")
	m.line("if.nz %s _ %q %q", seen, forward, copied)
	m.cur = keep
	m.line("store _ %s #0 %s _", at, cur)
	m.line("ret #0")
	m.cur = forward
	moved := m.reg()
	m.line("load %s %s #0 _ _", moved, blk)
	m.line("store _ %s #0 %s _", at, moved)
	m.line("ret #0")
	m.cur = copied
	m.line("store _ %s #0 %s _", wa, m.op("or", word, bit))
	// words copies n words of blk to a fresh block and records its final
	// value address; it returns the copy's value address.
	words := func(n string) string {
		dst := m.reg()
		m.line("alloc %s %s _ _ _", dst, n)
		m.loop(n, func(k string) {
			x := m.reg()
			m.line("load %s %s %s _ _", x, blk, k)
			m.line("store _ %s %s %s _", dst, k, x)
		})
		value := m.op("add", dst, "#"+strconv.FormatUint(s.offset(), 10))
		final := m.op("sub", value, delta)
		m.line("store _ %s #0 %s _", blk, final)
		m.line("store _ %s #0 %s _", at, final)
		return value
	}
	ctor := func(k, tagWords int) {
		fields := s.ctors[k]
		n := tagWords + len(fields)
		dst := m.reg()
		m.line("alloc %s #%d _ _ _", dst, n)
		for i := range n {
			x := m.reg()
			m.line("load %s %s #%d _ _", x, blk, i)
			m.line("store _ %s #%d %s _", dst, i, x)
		}
		final := m.op("sub", dst, delta)
		m.line("store _ %s #0 %s _", blk, final)
		m.line("store _ %s #0 %s _", at, final)
		spine := s.spine(k)
		for j, f := range fields {
			if f.kind == evacWord || j == spine {
				continue
			}
			y := m.reg()
			m.line("load %s %s #%d _ _", y, dst, tagWords+j)
			call(f, y, m.op("add", dst, "#"+strconv.Itoa(8*(tagWords+j))))
		}
		if spine < 0 {
			m.line("ret #0")
			return
		}
		next := m.reg()
		m.line("load %s %s #%d _ _", next, dst, tagWords+spine)
		nextAt := m.op("add", dst, "#"+strconv.Itoa(8*(tagWords+spine)))
		curArgs = append(curArgs, fmt.Sprintf("%q: %s", m.cur, next))
		atArgs = append(atArgs, fmt.Sprintf("%q: %s", m.cur, nextAt))
		m.line("br %q", loop)
	}
	switch s.kind {
	case evacBlock:
		if !s.tagged() {
			ctor(0, 0)
			break
		}
		tag := m.reg()
		m.line("load %s %s #0 _ _", tag, blk)
		for k := range s.ctors {
			if k == len(s.ctors)-1 {
				ctor(k, 1)
				break
			}
			this, next := m.block("evac_ctor"), m.block("evac_tag")
			m.line("if.eq %s #%d %q %q", tag, k, this, next)
			m.cur = this
			ctor(k, 1)
			m.cur = next
		}
	case evacArray:
		n := m.reg()
		m.line("load %s %s #0 _ _", n, blk)
		arr := words(m.op("add", n, "#1"))
		if s.elem.kind != evacWord {
			m.loop(n, func(k string) {
				y := m.reg()
				m.line("load %s %s %s _ _", y, arr, k)
				call(s.elem, y, m.op("add", arr, m.op("shl", k, "#3")))
			})
		}
		m.line("ret #0")
	case evacString:
		n := m.reg()
		m.line("load %s %s #0 _ _", n, blk)
		data := m.op("sar", m.op("add", n, "#8"), "#3")
		words(m.op("add", data, "#1"))
		m.line("ret #0")
	case evacMatrix:
		rows, cols := m.reg(), m.reg()
		m.line("load %s %s #0 _ _", rows, blk)
		m.line("load %s %s #1 _ _", cols, blk)
		words(m.op("add", m.op("mul", rows, cols), "#2"))
		m.line("ret #0")
	}
	m.blocks[loop][0] = fmt.Sprintf("  phi %s _ _ _ _ [%s]", cur, strings.Join(curArgs, ", "))
	m.blocks[loop][1] = fmt.Sprintf("  phi %s _ _ _ _ [%s]", at, strings.Join(atArgs, ", "))
	return m.text(name, 5)
}
