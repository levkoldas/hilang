package verify

import (
	"errors"
	"testing"
)

func TestByteIdentical(t *testing.T) {
	if r := ByteIdentical([]byte("a"), []byte("a")); !r.OK {
		t.Fatalf("identical artifacts rejected: %+v", r)
	}
	if r := ByteIdentical([]byte("a"), []byte("b")); r.OK {
		t.Fatalf("different artifacts accepted: %+v", r)
	}
}

func TestRepro(t *testing.T) {
	r, err := Repro(func() ([]byte, error) { return []byte("stable"), nil }, 3)
	if err != nil || !r.OK {
		t.Fatalf("repro failed: %+v %v", r, err)
	}
	_, err = Repro(func() ([]byte, error) { return nil, errors.New("boom") }, 2)
	if err == nil {
		t.Fatal("producer error not propagated")
	}
}
