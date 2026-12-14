package backend

// Reference forms of the runtime functions (io.go): the build stage proves
// each generated runtime function equal to its form here (refRuntime).
// Parameters are read in order; the standard-output buffer hi%stdout is a
// word of pending bytes followed by stdoutCapacity bytes.

// refRuntimeText maps a runtime function and whether standard output is
// buffered to its reference MIR.
var refRuntimeText = map[string][2]string{
	// hi%out (fd, p, n) writes n bytes at p to fd. Unbuffered, or for a
	// descriptor other than 1, that is hi%writeAll. Buffered, bytes that
	// fit after the pending ones are copied there; otherwise the pending
	// bytes are written first, then the new ones are copied to the start
	// of the buffer when shorter than it, or written directly.
	rtOut: {`func "hi%out" (int, int, int) -> int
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
`},
	// hi%writeAll (fd, p, n) writes n bytes at p to fd, again after a
	// short write; a failed write exits ioErrorExitCode (77).
	rtWriteAll: {refWriteAll, refWriteAll},
	// hi%flush writes the pending bytes of the buffer and empties it.
	rtFlush: {refFlush, refFlush},
	// hi%writeInt (fd, n, newline) writes n in decimal, then a newline
	// when newline is 1: digits right to left from position 30 of the
	// 32-byte scratch hi%digits, from negated remainders when n < 0 (so
	// MinInt64 prints), a '-' before them when n < 0.
	rtWriteInt: {refWriteInt, refWriteInt},
	// hi%readAll (fd) reads fd to its end into one string grown in place
	// at the arena top by readAllChunk words (a growth not contiguous with
	// it exits 71), a NUL after the bytes; the unused tail returns to the
	// arena. Buffered, reading descriptor 0 flushes the output first. A
	// failed read exits 77.
	rtReadAll: {`func "hi%readAll" (int) -> int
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
`},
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

// refRuntimeFunction is the reference form of runtime function name.
func refRuntimeFunction(name string, _ *dataLayout, buffered bool) (Function, bool) {
	text, ok := refRuntimeText[name]
	if !ok {
		return Function{}, false
	}
	k := 0
	if buffered {
		k = 1
	}
	fn, err := ParseFunction(text[k])
	if err != nil {
		panic("backend: reference runtime function " + name + ": " + err.Error())
	}
	return *fn, true
}
