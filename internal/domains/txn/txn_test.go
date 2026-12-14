package txn

import "testing"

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
	if _, err := h.CommitOrder(); err == nil {
		t.Fatal("write skew explained by a serial order")
	}
	if fix := h.MakeSerializable(); len(fix) == 0 {
		t.Fatal("no read promoted")
	}
}

func TestSerialHistory(t *testing.T) {
	h := history("serializable",
		Op{Kind: "begin", Tx: 1}, Op{Kind: "write", Tx: 1, Key: "x", Value: 5}, Op{Kind: "commit", Tx: 1},
		Op{Kind: "begin", Tx: 2}, Op{Kind: "read", Tx: 2, Key: "x", Value: 5}, Op{Kind: "commit", Tx: 2})
	order, err := h.SerialOrder()
	if err != nil || len(order) != 2 || order[0] != 1 {
		t.Fatalf("order %v %v", order, err)
	}
	if err := h.CheckLevel(); err != nil {
		t.Fatal(err)
	}
	if o, err := h.CommitOrder(); err != nil || o[0] != 1 {
		t.Fatalf("commit order %v %v", o, err)
	}
}
