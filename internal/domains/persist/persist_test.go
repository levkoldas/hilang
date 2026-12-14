package persist

import "testing"

func TestVectorDeepPathCopying(t *testing.T) {
	var ops []Op
	for i := range 2000 {
		ops = append(ops, Op{Kind: "push", N: []int64{int64(i)}})
		if i == 1100 {
			ops = append(ops, Op{Kind: "snapshot", S: []string{"mid"}}, Op{Kind: "transient"})
		}
		if i == 1500 {
			ops = append(ops, Op{Kind: "persistent"})
		}
	}
	ops = append(ops, Op{Kind: "assoc", N: []int64{1050, -1}})
	r, err := Program{Decl: "v", Ops: ops}.RunVector()
	if err != nil {
		t.Fatal(err)
	}
	if r.Size != 2000 || r.Contents[1050] != -1 || r.Contents[1999] != 1999 {
		t.Fatalf("contents wrong: %d %d", r.Size, r.Contents[1050])
	}
	// One assoc on a 3-level trie copies exactly 3 nodes, so almost all are shared.
	if r.Sharing < 950 {
		t.Fatalf("sharing %d‰", r.Sharing)
	}
}

func TestFingerTree(t *testing.T) {
	var ops []Op
	for i := range 1000 {
		k := "snoc"
		if i%3 == 0 {
			k = "cons"
		}
		ops = append(ops, Op{Kind: k, N: []int64{int64(i)}})
	}
	if n, err := (Program{Decl: "f", Ops: ops}).RunFinger(); err != nil || n != 1000 {
		t.Fatal(n, err)
	}
}
