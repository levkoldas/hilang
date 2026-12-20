package backend

// Reference forms of the runtime functions where threads share the
// output (io.go outputThreads: Linux and wasi-threads). hi%lock takes the
// output lock — the word hi%outlock: 0 free, 1 held, 2 held with waiters
// — by a compare-and-swap of 0 → 1; failing that, until a compare-and-swap
// of 0 → 2 succeeds, it marks a held lock 2 by a compare-and-swap of
// 1 → 2 and, unless that found the lock free, waits on the word while it
// is 2. hi%unlock decrements the word and, when that found 2 (waiters),
// stores 0 and wakes one. hi%out takes the lock around hi%outLocked, the
// unthreaded hi%out's body; hi%flush, hi%writeInt, hi%writeChar and
// hi%put hold it from entry to every return, the latter three writing
// through hi%outLocked, hi%put flushing the buffer in line.

const refOutThreaded = `func "hi%out" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  call v3 _ _ _ _ @"hi%lock"
  call v4 _ _ _ _ @"hi%outLocked" (v0 v1 v2)
  call v5 _ _ _ _ @"hi%unlock"
  ret #0
`

const refFlushThreaded = `func "hi%flush" () -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  call v0 _ _ _ _ @"hi%lock"
  dataaddr v1 _ _ _ _ @"hi%stdout"
  load v2 v1 #0 _ _
  if.ne v2 #0 "pending" "flushed"
block "pending":
  add v3 v1 #8 _ _
  call v4 _ _ _ _ @"hi%writeAll" (#1 v3 v2)
  store _ v1 #0 #0 _
  br "flushed"
block "flushed":
  call v5 _ _ _ _ @"hi%unlock"
  ret #0
`

const refWriteIntThreaded = `func "hi%writeInt" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  call v3 _ _ _ _ @"hi%lock"
  dataaddr v4 _ _ _ _ @"hi%digits"
  storeb _ v4 #31 #10 _
  br "digits"
block "digits":
  phi v5 _ _ _ _ ["entry": #31, "digits": v7]
  phi v6 _ _ _ _ ["entry": v1, "digits": v8]
  mod v9 v6 #10 _ _
  sub v10 #0 v9 _ _
  select.lt v11 v9 #0 v10 v9
  add v12 v11 #48 _ _
  sub v7 v5 #1 _ _
  storeb _ v4 v7 v12 _
  div v8 v6 #10 _ _
  if.ne v8 #0 "digits" "digits_done"
block "digits_done":
  sub v13 v7 #1 _ _
  select.lt v14 v1 #0 v13 v7
  storeb _ v4 v13 #45 _
  add v15 v4 v14 _ _
  add v16 v2 #31 _ _
  sub v17 v16 v14 _ _
  call v18 _ _ _ _ @"hi%outLocked" (v0 v15 v17)
  call v19 _ _ _ _ @"hi%unlock"
  ret #0
`

const refWriteCharThreaded = `func "hi%writeChar" (int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  call v2 _ _ _ _ @"hi%lock"
  dataaddr v3 _ _ _ _ @"hi%char"
  if.lt v1 #128 "char1" "char_more"
block "char1":
  storeb _ v3 #0 v1 _
  call v4 _ _ _ _ @"hi%outLocked" (v0 v3 #1)
  call v5 _ _ _ _ @"hi%unlock"
  ret #0
block "char_more":
  if.lt v1 #2048 "char2" "char_more3"
block "char2":
  sar v6 v1 #6 _ _
  or v7 v6 #192 _ _
  storeb _ v3 #0 v7 _
  sar v8 v1 #0 _ _
  and v9 v8 #63 _ _
  or v10 v9 #128 _ _
  storeb _ v3 #1 v10 _
  call v11 _ _ _ _ @"hi%outLocked" (v0 v3 #2)
  call v12 _ _ _ _ @"hi%unlock"
  ret #0
block "char_more3":
  if.lt v1 #65536 "char3" "char4"
block "char3":
  sar v13 v1 #12 _ _
  or v14 v13 #224 _ _
  storeb _ v3 #0 v14 _
  sar v15 v1 #6 _ _
  and v16 v15 #63 _ _
  or v17 v16 #128 _ _
  storeb _ v3 #1 v17 _
  sar v18 v1 #0 _ _
  and v19 v18 #63 _ _
  or v20 v19 #128 _ _
  storeb _ v3 #2 v20 _
  call v21 _ _ _ _ @"hi%outLocked" (v0 v3 #3)
  call v22 _ _ _ _ @"hi%unlock"
  ret #0
block "char4":
  sar v23 v1 #18 _ _
  or v24 v23 #240 _ _
  storeb _ v3 #0 v24 _
  sar v25 v1 #12 _ _
  and v26 v25 #63 _ _
  or v27 v26 #128 _ _
  storeb _ v3 #1 v27 _
  sar v28 v1 #6 _ _
  and v29 v28 #63 _ _
  or v30 v29 #128 _ _
  storeb _ v3 #2 v30 _
  sar v31 v1 #0 _ _
  and v32 v31 #63 _ _
  or v33 v32 #128 _ _
  storeb _ v3 #3 v33 _
  call v34 _ _ _ _ @"hi%outLocked" (v0 v3 #4)
  call v35 _ _ _ _ @"hi%unlock"
  ret #0
`

const refLock = `func "hi%lock" () -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  dataaddr v0 _ _ _ _ @"hi%outlock"
  atomic v1 _ _ _ _ @"cas" (v0 #0 #0 #1)
  if.eq v1 #0 "locked" "lock_wait"
block "locked":
  ret #0
block "lock_wait":
  atomic v2 _ _ _ _ @"cas" (v0 #0 #1 #2)
  if.eq v2 #0 "lock_retry" "lock_sleep"
block "lock_sleep":
  sys v3 _ _ _ _ @"futex_wait" (v0 #2)
  br "lock_retry"
block "lock_retry":
  atomic v4 _ _ _ _ @"cas" (v0 #0 #0 #2)
  if.eq v4 #0 "locked" "lock_wait"
`

const refUnlock = `func "hi%unlock" () -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  dataaddr v0 _ _ _ _ @"hi%outlock"
  atomic v1 _ _ _ _ @"add" (v0 #0 #-1)
  if.eq v1 #1 "unlocked" "lock_wake"
block "unlocked":
  ret #0
block "lock_wake":
  atomic v2 _ _ _ _ @"set" (v0 #0 #0)
  sys v3 _ _ _ _ @"futex_wake" (v0)
  br "unlocked"
`

const refPutLinux = `func "hi%put" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  call v3 _ _ _ _ @"hi%lock"
  br "put_head"
block "put_head":
  phi v4 _ _ _ _ ["entry": v1, "put_more": v9]
  phi v5 _ _ _ _ ["entry": v2, "put_more": v10]
  if.gt v5 #0 "put_write" "put_done"
block "put_write":
  sys v6 _ _ _ _ @"write" (v0 v4 v5)
  if.lt v6 #0 "put_failed" "put_wrote"
block "put_done":
  call v11 _ _ _ _ @"hi%unlock"
  ret #0
block "put_failed":
  call v7 _ _ _ _ @"hi%unlock"
  ret v6
block "put_wrote":
  if.eq v6 #0 "put_stuck" "put_more"
block "put_stuck":
  call v8 _ _ _ _ @"hi%unlock"
  ret #-5
block "put_more":
  add v9 v4 v6 _ _
  sub v10 v5 v6 _ _
  br "put_head"
`

const refPutLinuxBuffered = `func "hi%put" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  call v3 _ _ _ _ @"hi%lock"
  if.eq v0 #1 "put_flush" "put"
block "put_flush":
  dataaddr v4 _ _ _ _ @"hi%stdout"
  load v5 v4 #0 _ _
  if.ne v5 #0 "pending" "flushed"
block "put":
  br "put_head"
block "pending":
  add v6 v4 #8 _ _
  call v7 _ _ _ _ @"hi%writeAll" (#1 v6 v5)
  store _ v4 #0 #0 _
  br "flushed"
block "flushed":
  br "put"
block "put_head":
  phi v8 _ _ _ _ ["put": v1, "put_more": v13]
  phi v9 _ _ _ _ ["put": v2, "put_more": v14]
  if.gt v9 #0 "put_write" "put_done"
block "put_write":
  sys v10 _ _ _ _ @"write" (v0 v8 v9)
  if.lt v10 #0 "put_failed" "put_wrote"
block "put_done":
  call v15 _ _ _ _ @"hi%unlock"
  ret #0
block "put_failed":
  call v11 _ _ _ _ @"hi%unlock"
  ret v10
block "put_wrote":
  if.eq v10 #0 "put_stuck" "put_more"
block "put_stuck":
  call v12 _ _ _ _ @"hi%unlock"
  ret #-5
block "put_more":
  add v13 v8 v10 _ _
  sub v14 v9 v10 _ _
  br "put_head"
`

const refPutWasiThreaded = `func "hi%put" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  call v3 _ _ _ _ @"hi%lock"
  br "put_head"
block "put_head":
  phi v4 _ _ _ _ ["entry": v1, "put_more": v16]
  phi v5 _ _ _ _ ["entry": v2, "put_more": v17]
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
  call v18 _ _ _ _ @"hi%unlock"
  ret #0
block "put_failed":
  call v14 _ _ _ _ @"hi%unlock"
  ret v13
block "put_wrote":
  if.eq v13 #0 "put_stuck" "put_more"
block "put_stuck":
  call v15 _ _ _ _ @"hi%unlock"
  ret #-5
block "put_more":
  add v16 v4 v13 _ _
  sub v17 v5 v13 _ _
  br "put_head"
`

const refPutWasiThreadedBuffered = `func "hi%put" (int, int, int) -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  param v2 _ #2 _ _
  call v3 _ _ _ _ @"hi%lock"
  if.eq v0 #1 "put_flush" "put"
block "put_flush":
  dataaddr v4 _ _ _ _ @"hi%stdout"
  load v5 v4 #0 _ _
  if.ne v5 #0 "pending" "flushed"
block "put":
  br "put_head"
block "pending":
  add v6 v4 #8 _ _
  call v7 _ _ _ _ @"hi%writeAll" (#1 v6 v5)
  store _ v4 #0 #0 _
  br "flushed"
block "flushed":
  br "put"
block "put_head":
  phi v8 _ _ _ _ ["put": v1, "put_more": v20]
  phi v9 _ _ _ _ ["put": v2, "put_more": v21]
  if.gt v9 #0 "put_write" "put_done"
block "put_write":
  sys v10 _ _ _ _ @"write" (v0 v8 v9)
  dataaddr v11 _ _ _ _ @"$errnos"
  sub v12 #0 v10 _ _
  select.lt v13 v10 #0 v12 #0
  select.gt v14 v13 #76 #29 v13
  loadb v15 v11 v14 _ _
  sub v16 #0 v15 _ _
  select.lt v17 v10 #0 v16 v10
  if.lt v17 #0 "put_failed" "put_wrote"
block "put_done":
  call v22 _ _ _ _ @"hi%unlock"
  ret #0
block "put_failed":
  call v18 _ _ _ _ @"hi%unlock"
  ret v17
block "put_wrote":
  if.eq v17 #0 "put_stuck" "put_more"
block "put_stuck":
  call v19 _ _ _ _ @"hi%unlock"
  ret #-5
block "put_more":
  add v20 v8 v17 _ _
  sub v21 v9 v17 _ _
  br "put_head"
`
