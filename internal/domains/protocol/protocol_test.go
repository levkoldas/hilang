package protocol

import "testing"

func atom(n string) *Term              { return &Term{Name: n} }
func fn(f string, args ...*Term) *Term { return normalize(&Term{Fn: f, Args: args}) }

func dh() Protocol {
	g, x, y, k, m := atom("g"), atom("x"), atom("y"), atom("k"), atom("m")
	return Protocol{Decl: "dh", Fresh: map[string]bool{"x": true, "y": true, "m": true}, LongTerm: map[string]bool{"k": true},
		Roles: []string{"A", "B"},
		Actions: []Action{
			{Op: "send", Role: "A", Terms: []*Term{fn("pair", fn("exp", g, x), fn("enc", k, fn("h", fn("exp", g, x))))}},
			{Op: "send", Role: "B", Terms: []*Term{fn("exp", g, y)}},
			{Op: "send", Role: "A", Terms: []*Term{fn("enc", fn("h", fn("exp", fn("exp", g, y), x)), m)}},
		},
		Secrets: []*Term{fn("exp", fn("exp", g, x), y), m},
	}
}

func TestDiffieHellmanSecrecyAndForwardSecrecy(t *testing.T) {
	pr := dh()
	if err := pr.CheckSecrecyAndAuthentication(); err != nil {
		t.Fatal(err)
	}
	if err := pr.CheckForwardSecrecy(); err != nil {
		t.Fatal(err)
	}
	// Encrypting the payload under the long-term key breaks forward secrecy.
	pr.Actions[2].Terms[0] = fn("enc", atom("k"), atom("m"))
	if pr.CheckSecrecyAndAuthentication() != nil {
		t.Fatal("secrecy should still hold without compromise")
	}
	if pr.CheckForwardSecrecy() == nil {
		t.Fatal("forward secrecy accepted with a long-term-key payload")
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
	if _, err := pr.CheckNoLeak(); err == nil {
		t.Fatal("leak accepted")
	}
}

// The Diffie–Hellman equation holds after normalizing twice, and the
// ProVerif model of the handshake passes the structural check while a
// model sending an undeclared function does not.
func TestNormalizationAndProVerif(t *testing.T) {
	e := fn("exp", fn("exp", atom("g"), atom("y")), atom("x"))
	if normalize(e).String() != fn("exp", fn("exp", atom("g"), atom("x")), atom("y")).String() {
		t.Fatalf("exp not normalized: %s", normalize(e))
	}
	pv := dh().ProVerif()
	if err := CheckProVerif(pv); err != nil {
		t.Fatalf("%v\n%s", err, pv)
	}
	bad := dh()
	bad.Actions[1].Terms[0] = &Term{Fn: "mac", Args: []*Term{atom("y")}}
	if CheckProVerif(bad.ProVerif()) == nil {
		t.Fatal("an undeclared function accepted")
	}
}
