package protocol

import (
	"strings"
	"testing"
)

func atom(n string) *Term              { return &Term{Name: n} }
func fn(f string, args ...*Term) *Term { return normalize(&Term{Fn: f, Args: args}) }

func act(op, role string, terms ...*Term) Action { return Action{Op: op, Role: role, Terms: terms} }

// sigDH is Diffie–Hellman with tagged MACs under the long-term key k.
func sigDH() Protocol {
	g, x, y, k := atom("g"), atom("x"), atom("y"), atom("k")
	gx, gy := fn("exp", g, x), fn("exp", g, y)
	gxy := fn("exp", gx, y)
	macB := fn("enc", k, fn("pair", atom("B"), fn("pair", gx, gy)))
	macA := fn("enc", k, fn("pair", atom("A"), fn("pair", gx, gy)))
	return Protocol{Decl: "dh", Fresh: map[string]bool{"x": true, "y": true}, LongTerm: map[string]bool{"k": true},
		Roles: []string{"A", "B"},
		Actions: []Action{
			act("send", "A", gx), act("recv", "A", gy), act("recv", "A", macB), act("begin", "A", atom("run"), gxy), act("send", "A", macA),
			act("recv", "B", gx), act("send", "B", gy), act("send", "B", macB), act("recv", "B", macA), act("end", "B", atom("run"), gxy),
		},
		Secrets: []*Term{gxy},
	}
}

// plainDH drops the MACs.
func plainDH() Protocol {
	pr := sigDH()
	pr.LongTerm = map[string]bool{}
	var acts []Action
	for _, a := range pr.Actions {
		if t := a.Terms[len(a.Terms)-1]; t.Fn != "enc" {
			acts = append(acts, a)
		}
	}
	pr.Actions = acts
	return pr
}

// The roles compile to what their agents can do: A receives g^y into an
// opaque variable and computes the key from it; B opens nothing it cannot
// check.
func TestCompileAliceAndBob(t *testing.T) {
	scripts, err := sigDH().Compile()
	if err != nil {
		t.Fatal(err)
	}
	a := scripts[0]
	if a.Steps[1].T.String() != "?A0" || a.Steps[2].T.String() != "enc(k, pair(B, pair(exp(g, x), ?A0)))" {
		t.Fatalf("A receives %s then %s", a.Steps[1].T, a.Steps[2].T)
	}
	if len(a.Claims) != 1 || a.Claims[0].T.String() != "exp(?A0, x)" {
		t.Fatalf("A claims %v", a.Claims)
	}
	if strings.Join(a.Generated, ",") != "x" || strings.Join(scripts[1].Generated, ",") != "y" {
		t.Fatalf("generated %v %v", a.Generated, scripts[1].Generated)
	}
}

func TestAuthenticatedDiffieHellman(t *testing.T) {
	pr := sigDH()
	a, err := pr.CheckSecrecyAndAuthentication()
	if err != nil {
		t.Fatal(err)
	}
	if a.Sessions != 2*Sessions || a.Runs < 10 {
		t.Fatalf("%d sessions, %d states", a.Sessions, a.Runs)
	}
	if _, err := pr.CheckForwardSecrecy(); err != nil {
		t.Fatal(err)
	}
	if _, _, err := pr.CheckNoLeak(); err != nil {
		t.Fatal(err)
	}
}

// The man in the middle: plain Diffie–Hellman is secure against a passive
// attacker, but the active one answers A with its own share.
func TestManInTheMiddle(t *testing.T) {
	pr := plainDH()
	a, err := pr.Analyze(Secrecy)
	if err != nil || a.Attack == nil || !strings.Contains(a.Attack.What, "exp(g, @e, ") {
		t.Fatalf("plain Diffie–Hellman: %+v %v, want a key with the attacker's share", a.Attack, err)
	}
	if _, err := pr.CheckSecrecyAndAuthentication(); err == nil {
		t.Fatal("plain Diffie–Hellman accepted")
	}
}

// Without role tags both MACs look alike: the attacker replays B's own
// MAC back to B as A's.
func TestReflection(t *testing.T) {
	pr := sigDH()
	k, gx, gy := atom("k"), fn("exp", atom("g"), atom("x")), fn("exp", atom("g"), atom("y"))
	mac := fn("enc", k, fn("pair", gx, gy))
	for i := range pr.Actions {
		if t := pr.Actions[i].Terms[0]; t.Fn == "enc" {
			pr.Actions[i].Terms[0] = mac
		}
	}
	_, err := pr.CheckSecrecyAndAuthentication()
	if err == nil || !strings.Contains(err.Error(), "ends run") {
		t.Fatalf("untagged MACs: %v, want an agreement attack", err)
	}
}

func TestForwardSecrecyNeedsEphemerals(t *testing.T) {
	k, m := atom("k"), atom("m")
	pr := Protocol{Decl: "static", Fresh: map[string]bool{"m": true}, LongTerm: map[string]bool{"k": true}, Roles: []string{"A"},
		Actions: []Action{act("send", "A", fn("enc", k, m))}, Secrets: []*Term{m}}
	if _, err := pr.CheckSecrecyAndAuthentication(); err != nil {
		t.Fatal(err)
	}
	if _, err := pr.CheckForwardSecrecy(); err == nil || !strings.Contains(err.Error(), "revealing the long-term keys") {
		t.Fatalf("forward secrecy of a long-term-key payload: %v", err)
	}
}

func TestLeakAndKeyCycle(t *testing.T) {
	a, b := atom("a"), atom("b")
	pr := Protocol{Decl: "bad", Fresh: map[string]bool{"a": true, "b": true}, LongTerm: map[string]bool{}, Roles: []string{"A"},
		Actions: []Action{{Op: "send", Role: "A", Terms: []*Term{fn("pair", fn("enc", a, b), fn("enc", b, a))}}}}
	if pr.CheckComputationalSoundness() == nil {
		t.Fatal("key cycle accepted")
	}
	pr.Actions[0].Terms[0] = fn("pair", a, fn("enc", a, b))
	if _, _, err := pr.CheckNoLeak(); err == nil {
		t.Fatal("leak accepted")
	}
}

// The Diffie–Hellman equation holds after normalizing twice, and the
// ProVerif model of the handshake passes the structural check: A binds
// B's share and checks B's MAC against it.
func TestNormalizationAndProVerif(t *testing.T) {
	e := fn("exp", fn("exp", atom("g"), atom("y")), atom("x"))
	if normalize(e).String() != fn("exp", fn("exp", atom("g"), atom("x")), atom("y")).String() {
		t.Fatalf("exp not normalized: %s", normalize(e))
	}
	pv, err := sigDH().ProVerif()
	if err != nil {
		t.Fatal(err)
	}
	if err := CheckProVerif(pv); err != nil {
		t.Fatalf("%v\n%s", err, pv)
	}
	for _, want := range []string{"  let v_A0 = m1 in\n", "  if m2 = enc(k, pair(B, pair(exp(g, x), v_A0))) then\n",
		"query x: bitstring; inj-event(end_run(x)) ==> inj-event(begin_run(x)).\n", "  out(c, enc(exp(v_A0, x), secret_0_0));\n"} {
		if !strings.Contains(pv, want) {
			t.Fatalf("ProVerif model lacks %q:\n%s", want, pv)
		}
	}
	if CheckProVerif(strings.Replace(pv, "out(c, enc(", "out(c, enc(k, ", 1)) == nil {
		t.Fatal("a destructor at the wrong arity accepted")
	}
}
