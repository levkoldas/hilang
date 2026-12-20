package core

import (
	"strings"
	"testing"
)

// runChecks elaborates and kernel-checks each case: want "" must be
// accepted, otherwise rejected with a message containing want.
func runChecks(t *testing.T, head string, cases []struct{ name, body, want string }) {
	t.Helper()
	for _, c := range cases {
		err := checkSource(head + c.body)
		switch {
		case c.want == "" && err != nil:
			t.Errorf("%s: rejected: %v", c.name, err)
		case c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)):
			t.Errorf("%s: expected an error containing %q, got %v", c.name, c.want, err)
		}
	}
}

const sessionHead = `module t::sess where
  effect Chan { send : Int -> Int; recv : Int -> Int; choose : Cmd -> Int; branch : Cmd }
  data Cmd where
    More : Cmd
    Done : Cmd
  protocol Feed { producer : μX.⊕{More: !Int.X, Done: end}; consumer : μX.&{More: ?Int.X, Done: end} }
  protocol Ping { client : !Int.?Int.end; server : ?Int.!Int.end }
`

func TestSessionFidelity(t *testing.T) {
	runChecks(t, sessionHead, []struct{ name, body, want string }{
		{"recursive producer and consumer", `  total fn produce (c : sess producer) (n : Int) : Int ! {Chan}
    decreases n
    = if n ≤ 0 then perform choose(c, Done) else let a = perform choose(c, More) in let b = perform send(c, n) in produce c (n - 1)
  partial fn drain (c : sess consumer) (acc : Int) : Int ! {Chan}
    = match perform branch(c) with
      | More => let v = perform recv(c) in drain c (acc + v)
      | Done => acc
`, ""},
		{"offer through a let", `  partial fn drain (c : sess consumer) (acc : Int) : Int ! {Chan}
    = let l = perform branch(c) in match l with
      | More => let v = perform recv(c) in drain c (acc + v)
      | Done => acc
`, ""},
		{"operation in one branch only", `  total fn f (c : sess client) (b : Bool) : Int ! {Chan}
    = if b then let x = perform send(c, 1) in perform recv(c) else 0
`, "after one branch"},
		{"send in a match arm against the protocol", `  partial fn drain (c : sess consumer) (acc : Int) : Int ! {Chan}
    = match perform branch(c) with
      | More => let v = perform send(c, 1) in drain c (acc + v)
      | Done => acc
`, "whose state ?Int"},
		{"arm leaves the session unfinished", `  total fn drain (c : sess consumer) : Int ! {Chan}
    = match perform branch(c) with
      | Done => 0
      | More => 1
`, "branches must agree"},
		{"payload of the wrong type", `  total fn f (c : sess client) : Int ! {Chan}
    = let x = perform choose(c, More) in perform recv(c)
`, "sends Cmd on c, whose state !Int.?Int.end sends Int"},
		{"unfinished session", `  total fn f (c : sess client) : Int ! {Chan} = perform send(c, 1)
`, "orphan"},
		{"peer taken after use", `  total fn f : Int ! {Chan, alloc}
    = let c = (channel_new 1 as sess client) in let x = perform send(c, 1) in let s = (channel_peer c as sess server) in x
`, "before c is used"},
		{"closure capture", `  total fn f (c : sess client) : Int ! {Chan}
    = let g = fn (u : Int) => perform send(c, u) in 0
`, "captured by a closure"},
	})
}

func TestSessionProtocols(t *testing.T) {
	const head = "module t::proto where\n"
	runChecks(t, head, []struct{ name, body, want string }{
		{"dual pair", "  protocol P { a : !Int.?Bool.end; b : ?Int.!Bool.end }\n", ""},
		{"not dual", "  protocol P { a : !Int.end; b : !Int.end }\n", "not dual"},
		{"payload mismatch", "  protocol P { a : !Int.end; b : ?Bool.end }\n", "sends Int where b receives Bool"},
		{"labels not exhaustive", "  protocol P { a : ⊕{x: end, y: end}; b : &{x: end} }\n", "does not offer"},
		{"unguarded recursion", "  protocol P { a : μX.X; b : end }\n", "unguarded"},
		{"three-party ring", "  protocol R { a : b!Int.c?Int.end; b : a?Int.c!Int.end; c : b?Int.a!Int.end }\n", ""},
		{"three-party deadlock", "  protocol R { a : c?Int.b!Int.end; b : a?Int.c!Int.end; c : b?Int.a!Int.end }\n", "deadlock"},
		{"peer required", "  protocol R { a : !Int.end; b : a?Int.end; c : end }\n", "must name its peer"},
		{"one role", "  protocol P { a : end }\n", "at least two"},
	})
}

const capHead = `module t::caps where
  effect Dev { write : cap<Uart, W> -> Int -> Int; give : 1 cap<Uart, W> -> Int -> Int }
`

func TestCapabilities(t *testing.T) {
	runChecks(t, capHead, []struct{ name, body, want string }{
		{"enough rights", "  fn f (d : cap<Uart>) : Int ! {Dev} = perform write(d, 1)\n", ""},
		{"wrong rights", "  fn f (d : cap<Uart, R>) : Int ! {Dev} = perform write(d, 1)\n", "lacks the rights W"},
		{"wrong resource", "  fn f (d : cap<Disk>) : Int ! {Dev} = perform write(d, 1)\n", "another resource"},
		{"role denies rights", "  fn f (d : cap<Uart, W, val>) : Int = 0\n", "role val denies W"},
		{"tag authorizes nothing", "  fn f (d : cap<Uart, 0, tag>) : Int ! {Dev} = perform write(d, 1)\n", "lacks the rights W"},
		{"unique bound unrestricted", "  fn f (d : cap<Uart, R, iso>) : Int = 0\n", "multiplicity 1"},
		{"attenuate then use", "  fn f (1 d : cap<Uart, R|W, iso>) : Int ! {Dev}\n    = let r = revise(d, cap<Uart, W, iso>) in perform give(r, 1)\n", ""},
		{"attenuate to an aliasable capability", "  fn f (1 d : cap<Uart, R|W, iso>) : Int ! {Dev}\n    = let r = revise(d, cap<Uart, W, ref>) in perform write(r, 1) + perform write(r, 2)\n", ""},
		{"revise cannot amplify", "  fn f (1 d : cap<Uart, W, iso>) : Int\n    = let r = revise(d, cap<Uart, R|W, iso>) in revoke(r)\n", "can only attenuate"},
		{"use after revoke", "  fn f (1 d : cap<Uart, W, iso>) : Int ! {Dev}\n    = let u = revoke(d) in perform give(d, 1)\n", "used after revoke(d)"},
		{"revoke needs a unique capability", "  fn f (d : cap<Uart>) : Int = let u = revoke(d) in 0\n", "unique (iso or trn)"},
		{"revoke on one path", "  fn f (b : Bool) (1 d : cap<Uart, W, iso>) : Int ! {Dev}\n    = if b then let u = revoke(d) in 0 else 1\n", "inconsistent usage"},
		{"use after consume", "  fn f (x : Int) : Int = let y = consume(x) in x + y\n", "used after consume(x)"},
		{"consume moves", "  fn f (x : Int) : Int = let y = consume(x) in y + 1\n", ""},
		{"sbi after revoke", "  fn f (1 s : cap<SBI, X, iso>) : Int ! {sbi} = let u = revoke(s) in sbi_call 1 2 3 0 0\n", "needs a live cap<SBI>"},
		{"sbi without execute", "  fn f (s : cap<SBI, R>) : Int ! {sbi} = sbi_call 1 2 3 0 0\n", "needs a live cap<SBI>"},
		{"forged by channel_new", "  fn f : Int ! {alloc} = let d = (channel_new 1 as cap<Uart>) in 0\n", "channel_new makes a session endpoint"},
	})
}

const propHead = `module t::props where
  data Sq : SProp where
    SqI : Sq
  data Tagged (h : Sq) : Type where
    Tag : Int -> Tagged h
  data Two : Prop where
    L : Two
    R : Two
  data Hold : Prop where
    HoldI : Hold
`

func TestPropositions(t *testing.T) {
	runChecks(t, propHead, []struct{ name, body, want string }{
		{"SProp proofs are definitionally equal", "  total fn coerce (h1 : Sq) (h2 : Sq) (t : Tagged h1) : Tagged h2 = t\n", ""},
		{"Prop subsingleton eliminates into Type", "  total fn g (p : Hold) : Int = match p with\n    | HoldI => 3\n", ""},
		{"Prop large elimination", "  total fn pick (p : Two) : Int = match p with\n    | L => 0\n    | R => 1\n", "cannot be eliminated into Int"},
		{"SProp elimination into Type", "  total fn h (s : Sq) : Int = match s with\n    | SqI => 1\n", "cannot be eliminated into Int"},
	})
}
