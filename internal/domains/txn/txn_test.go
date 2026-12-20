package txn

import (
	"slices"
	"strings"
	"testing"
)

func history(level string, ops ...Op) History {
	h := History{Decl: "h", Txs: map[int64]*Tx{}, Level: level, Policies: map[string]string{}}
	for pos, op := range ops {
		op.Pos = pos
		switch op.Kind {
		case "begin":
			h.Txs[op.Tx] = &Tx{ID: op.Tx, Begin: pos, End: -1}
			h.Order = append(h.Order, op.Tx)
		case "commit":
			h.Txs[op.Tx].End, h.Txs[op.Tx].Committed = pos, true
		default:
			h.Txs[op.Tx].Ops = append(h.Txs[op.Tx].Ops, op)
			h.Ops = append(h.Ops, op)
		}
	}
	return h
}

func TestWriteSkew(t *testing.T) {
	// Classic write skew: both read x and y, each writes the other.
	h := history("snapshot",
		Op{Kind: "begin", Tx: 1}, Op{Kind: "begin", Tx: 2},
		Op{Kind: "read", Tx: 1, Key: "x"}, Op{Kind: "read", Tx: 1, Key: "y"},
		Op{Kind: "read", Tx: 2, Key: "x"}, Op{Kind: "read", Tx: 2, Key: "y"},
		Op{Kind: "write", Tx: 1, Key: "x", Value: 1}, Op{Kind: "write", Tx: 2, Key: "y", Value: 1},
		Op{Kind: "commit", Tx: 1}, Op{Kind: "commit", Tx: 2})
	if err := h.CheckLevel(); err != nil {
		t.Fatalf("snapshot isolation allows write skew: %v", err)
	}
	if _, err := h.SerialOrder(); err == nil {
		t.Fatal("write skew accepted as conflict-serializable")
	}
	if _, _, err := h.BlackboxSerial(); err == nil || !strings.Contains(err.Error(), "cycle 1 → 2 → 1") {
		t.Fatalf("write skew: polygraph verdict %v, want the forced cycle 1 → 2 → 1", err)
	}
	if e, err := h.ClientCentric(); err != nil || len(e.Order) != 2 || e.Reads[1] != 0 {
		t.Fatalf("CT_SI execution %+v %v, want the second transaction to read the initial state", e, err)
	}
	ser := h
	ser.Level = "serializable"
	if _, err := ser.ClientCentric(); err == nil {
		t.Fatal("CT_SER accepts write skew")
	}
	levels, err := h.Hierarchy()
	if err != nil {
		t.Fatal(err)
	}
	want := []Reuse{{"serializable", false, "serializable"}, {"snapshot", true, "snapshot"}, {"read_committed", true, "snapshot"}}
	if !slices.Equal(levels, want) {
		t.Fatalf("hierarchy %v, want %v", levels, want)
	}
	ps := h.Promotions()
	if len(ps) != 2 || ps[0].Tx != 1 || ps[0].Key != "y" || ps[1].Tx != 2 || ps[1].Key != "x" {
		t.Fatalf("promotions %+v, want the reads of y by 1 and x by 2", ps)
	}
}

// TestBlackboxLongChain checks a serial chain of 40 transactions, each
// reading its predecessor's write: the polygraph orders them completely,
// so the search places each transaction once.
func TestBlackboxLongChain(t *testing.T) {
	var ops []Op
	for i := int64(1); i <= 40; i++ {
		ops = append(ops, Op{Kind: "begin", Tx: i}, Op{Kind: "read", Tx: i, Key: "x", Value: i - 1},
			Op{Kind: "write", Tx: i, Key: "x", Value: i}, Op{Kind: "commit", Tx: i})
	}
	h := history("serializable", ops...)
	e, pg, err := h.BlackboxSerial()
	if err != nil {
		t.Fatal(err)
	}
	if len(e.Order) != 40 || e.Order[0] != 1 || e.Order[39] != 40 || e.Explored != 40 {
		t.Fatalf("witness %v after %d states", e.Order, e.Explored)
	}
	if pg.Constraints == 0 || len(pg.Edges) < 39 {
		t.Fatalf("polygraph %+v", pg)
	}
}

// TestBlackboxForcedConstraint: 3 reads 1's x and 2's w, while 2 read 1's
// y and overwrote x. Of the constraint 2 → 1 ∨ 3 → 2 (x), both sides close
// a cycle with the known edges 1 → 2 and 2 → 3: 3 read a stale x.
func TestBlackboxForcedConstraint(t *testing.T) {
	h := history("serializable",
		Op{Kind: "begin", Tx: 1}, Op{Kind: "write", Tx: 1, Key: "x", Value: 1}, Op{Kind: "write", Tx: 1, Key: "y", Value: 1}, Op{Kind: "commit", Tx: 1},
		Op{Kind: "begin", Tx: 2}, Op{Kind: "read", Tx: 2, Key: "y", Value: 1}, Op{Kind: "write", Tx: 2, Key: "x", Value: 2}, Op{Kind: "write", Tx: 2, Key: "w", Value: 5}, Op{Kind: "commit", Tx: 2},
		Op{Kind: "begin", Tx: 3}, Op{Kind: "read", Tx: 3, Key: "x", Value: 1}, Op{Kind: "read", Tx: 3, Key: "w", Value: 5}, Op{Kind: "commit", Tx: 3})
	if _, _, err := h.BlackboxSerial(); err == nil || !strings.Contains(err.Error(), "forces the cycle") {
		t.Fatalf("verdict %v, want a forced cycle", err)
	}
	if e, err := h.ClientCentric(); err == nil {
		t.Fatalf("CT_SER accepts the stale read with execution %v", e.Order)
	}
}
