// Package storage implements the erasure-coded storage passes of §33.4
// with real codes over GF(2⁸): systematic Reed–Solomon (Cauchy generator,
// MDS) and Azure-style locally repairable codes (Huang et al., ATC 2012).
//
// The trace of `Storage` operations:
//
//	code("rs", n, k) | code("lrc", k, groups, globals)
//	payload("bytes …")               one data byte per data shard (k values)
//	stripe("s", "write"|"parity"|"commit"|"crash"|"recover")
//	place(shard, rack), racks(failures_tolerated)
//	lost(shard)                     shard to repair
//	workload(read_milli, repair_milli, overhead_milli)   weights for code selection
package storage

import (
	"fmt"
	"sort"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// GF(2⁸) with the AES polynomial x⁸+x⁴+x³+x+1 via log/exp tables.
var gfExp [512]byte
var gfLog [256]byte

func init() {
	x := 1
	for i := range 255 {
		gfExp[i] = byte(x)
		gfLog[x] = byte(i)
		x <<= 1
		if x&0x100 != 0 {
			x ^= 0x11b
		}
		// 0x03 is a generator for this polynomial; multiply by 3 = x·2 ⊕ x.
		x ^= int(gfExp[i])
	}
	for i := 255; i < 512; i++ {
		gfExp[i] = gfExp[i-255]
	}
}

func mul(a, b byte) byte {
	if a == 0 || b == 0 {
		return 0
	}
	return gfExp[int(gfLog[a])+int(gfLog[b])]
}

func inv(a byte) byte { return gfExp[255-int(gfLog[a])] }

type Code struct {
	Kind            string
	N, K            int
	Groups, Globals int
}

// Generator returns the n×k systematic generator matrix: identity rows,
// then parity rows. RS parities are Cauchy rows 1/(x_i + y_j), so every
// k×k submatrix is invertible (MDS). LRC: one XOR parity per local group,
// then global Cauchy parities.
func (c Code) Generator() [][]byte {
	var g [][]byte
	for i := range c.K {
		row := make([]byte, c.K)
		row[i] = 1
		g = append(g, row)
	}
	cauchy := func(i int) []byte {
		row := make([]byte, c.K)
		for j := range c.K {
			row[j] = inv(byte(c.K+i) ^ byte(j))
		}
		return row
	}
	switch c.Kind {
	case "rs":
		for i := range c.N - c.K {
			g = append(g, cauchy(i))
		}
	case "lrc":
		size := c.K / c.Groups
		for gi := range c.Groups {
			row := make([]byte, c.K)
			for j := gi * size; j < (gi+1)*size; j++ {
				row[j] = 1
			}
			g = append(g, row)
		}
		for i := range c.Globals {
			g = append(g, cauchy(i))
		}
	}
	return g
}

// Encode returns the n shard bytes.
func (c Code) Encode(data []byte) []byte {
	g := c.Generator()
	out := make([]byte, len(g))
	for i, row := range g {
		var s byte
		for j, x := range row {
			s ^= mul(x, data[j])
		}
		out[i] = s
	}
	return out
}

// solve inverts the generator rows of the available shards by Gauss–Jordan
// elimination over GF(2⁸), O(k³), returning the data or an error when the
// rows are not of full rank.
func (c Code) solve(avail []int, shards []byte) ([]byte, error) {
	g := c.Generator()
	k := c.K
	var rows [][]byte
	for _, i := range avail {
		r := append(append([]byte(nil), g[i]...), shards[i])
		rows = append(rows, r)
	}
	rank := 0
	for col := 0; col < k && rank < len(rows); col++ {
		piv := -1
		for r := rank; r < len(rows); r++ {
			if rows[r][col] != 0 {
				piv = r
				break
			}
		}
		if piv < 0 {
			continue
		}
		rows[rank], rows[piv] = rows[piv], rows[rank]
		f := inv(rows[rank][col])
		for j := range rows[rank] {
			rows[rank][j] = mul(rows[rank][j], f)
		}
		for r := range rows {
			if r != rank && rows[r][col] != 0 {
				m := rows[r][col]
				for j := range rows[r] {
					rows[r][j] ^= mul(m, rows[rank][j])
				}
			}
		}
		rank++
	}
	if rank < k {
		return nil, fmt.Errorf("storage: erasure pattern is not decodable (rank %d < %d)", rank, k)
	}
	data := make([]byte, k)
	for r := range k {
		col := 0
		for col < k && rows[r][col] == 0 {
			col++
		}
		data[col] = rows[r][k]
	}
	return data, nil
}

// CheckParams validates code parameters ("code-param-check").
func (c Code) CheckParams() error {
	switch c.Kind {
	case "rs":
		if c.K < 1 || c.N <= c.K || c.N > 255 {
			return fmt.Errorf("storage: RS(%d,%d) needs 1 ≤ k < n ≤ 255", c.N, c.K)
		}
	case "lrc":
		if c.Groups < 1 || c.K%c.Groups != 0 || c.Globals < 1 || c.N > 255 {
			return fmt.Errorf("storage: LRC(k=%d, l=%d, r=%d) needs l | k and r ≥ 1", c.K, c.Groups, c.Globals)
		}
	default:
		return fmt.Errorf("storage: unknown code %q", c.Kind)
	}
	return nil
}

// Tolerance is the number of arbitrary erasures always decodable: n−k for
// MDS RS; r+1 for LRC (Azure LRC guarantee).
func (c Code) Tolerance() int {
	if c.Kind == "rs" {
		return c.N - c.K
	}
	return c.Globals + 1
}

type Program struct {
	Decl        string
	Span        ir.Span
	CodeSpan    ir.Span
	Open        bool // AnyCode: code-select chooses the code
	Plans       []Plan
	StripeSpans map[string][]ir.Span
	Code        Code
	Data        []byte
	Stripes     map[string][]string
	Place       map[int]int
	RackFail    int
	Weights     [3]float64
}

// DiagCode is the diagnostic code of a rejected storage program.
const DiagCode = "domain-storage"

var steps = map[string]string{"WriteData": "write", "WriteParity": "parity", "CommitStripe": "commit", "CrashStripe": "crash", "RecoverStripe": "recover"}

// Extract reads the std::storage `Storage` operations of each declaration.
func Extract(v *domains.View) ([]Program, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Program
	for _, t := range v.Events("Storage") {
		g := Program{Decl: t.Decl, Span: t.Span, Stripes: map[string][]string{}, StripeSpans: map[string][]ir.Span{}, Place: map[int]int{}}
		active := false
		for _, ev := range t.Events {
			nat := func(x domains.Value, what string) (int, error) {
				n, err := r.Int(x, ev.Span, what)
				return int(n), err
			}
			var err error
			switch ev.Op {
			case "code":
				g.CodeSpan = ev.Span
				c := ev.Values[0]
				ns := make([]int, len(c.Fields))
				for i, f := range c.Fields {
					if ns[i], err = nat(f, "a code parameter"); err != nil {
						return nil, err
					}
				}
				switch typed.Ctor(c) {
				case "ReedSolomon":
					g.Code = Code{Kind: "rs", N: ns[0], K: ns[1]}
				case "LocalRepair":
					g.Code = Code{Kind: "lrc", K: ns[0], Groups: ns[1], Globals: ns[2], N: ns[0] + ns[1] + ns[2]}
				case "AnyCode":
					g.Open = true
					g.Code = Code{Kind: "rs", K: ns[0], N: ns[0] + ns[1]}
				}
			case "payload":
				bs, err := r.Ints(ev.Values[0], ev.Span, "the payload")
				if err != nil {
					return nil, err
				}
				for _, b := range bs {
					if b < 0 || b > 255 {
						return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: %d is not a byte", t.Decl, b)
					}
					g.Data = append(g.Data, byte(b))
				}
			case "stripe":
				name, err := r.Str(ev.Values[0], ev.Span, "a stripe name")
				if err != nil {
					return nil, err
				}
				g.Stripes[name] = append(g.Stripes[name], steps[typed.Ctor(ev.Values[1])])
				g.StripeSpans[name] = append(g.StripeSpans[name], ev.Span)
			case "place":
				shard, err := r.IntField(ev.Values[0], "shard", ev.Span)
				if err != nil {
					return nil, err
				}
				rack, err := r.IntField(ev.Values[0], "rack", ev.Span)
				if err != nil {
					return nil, err
				}
				g.Place[int(shard)] = int(rack)
			case "rackFailures":
				if g.RackFail, err = nat(ev.Values[0], "the rack failures"); err != nil {
					return nil, err
				}
			case "repair":
				lost, err := r.IntField(ev.Values[0], "lostShard", ev.Span)
				if err != nil {
					return nil, err
				}
				hv, err := r.Field(ev.Values[0], "helpers", ev.Span)
				if err != nil {
					return nil, err
				}
				hs, err := r.Ints(hv, ev.Span, "the helpers")
				if err != nil {
					return nil, err
				}
				plan := Plan{Lost: int(lost), Span: ev.Span}
				for _, h := range hs {
					plan.Helpers = append(plan.Helpers, int(h))
				}
				g.Plans = append(g.Plans, plan)
			case "workload":
				for i, f := range []string{"reads", "repairs", "overhead"} {
					n, err := r.IntField(ev.Values[0], f, ev.Span)
					if err != nil {
						return nil, err
					}
					g.Weights[i] = float64(n) / 1000
				}
			default:
				continue
			}
			active = true
		}
		if active {
			out = append(out, g)
		}
	}
	return out, nil
}

// Plan is a repair plan of the program.
type Plan struct {
	Lost    int
	Helpers []int
	Span    ir.Span
}

// CheckPlans verifies every repair plan by executing it ("repair-plan-
// verify"): the helpers must be distinct surviving shards in range, and
// decoding from them alone must rebuild the lost shard's byte exactly. A
// plan with too few or the wrong helpers is rejected at its operation.
func (g Program) CheckPlans() (map[int]int, error) {
	shards := g.Code.Encode(g.Data)
	out := map[int]int{}
	for _, p := range g.Plans {
		if p.Lost < 0 || p.Lost >= g.Code.N {
			return nil, domains.Diagnostic(DiagCode, p.Span, "%s: shard %d is not a shard of the code", g.Decl, p.Lost)
		}
		seen := map[int]bool{}
		for _, h := range p.Helpers {
			if h < 0 || h >= g.Code.N || h == p.Lost || seen[h] {
				return nil, domains.Diagnostic(DiagCode, p.Span, "%s: helper %d is not a distinct surviving shard", g.Decl, h)
			}
			seen[h] = true
		}
		got, ok := g.rebuild(p, shards)
		if !ok || got != shards[p.Lost] {
			return nil, domains.Diagnostic(DiagCode, p.Span, "%s: shards %v cannot rebuild shard %d", g.Decl, p.Helpers, p.Lost)
		}
		out[p.Lost] = len(p.Helpers)
	}
	return out, nil
}

// rebuild recomputes the lost shard from the helpers: by the XOR of its
// local group when the helpers are that group (LRC), else by decoding.
func (g Program) rebuild(p Plan, shards []byte) (byte, bool) {
	if g.Code.Kind == "lrc" && p.Lost < g.Code.K+g.Code.Groups {
		size := g.Code.K / g.Code.Groups
		grp := p.Lost / size
		if p.Lost >= g.Code.K {
			grp = p.Lost - g.Code.K
		}
		group := map[int]bool{g.Code.K + grp: true}
		for j := grp * size; j < (grp+1)*size; j++ {
			group[j] = true
		}
		delete(group, p.Lost)
		local := len(p.Helpers) == len(group)
		for _, h := range p.Helpers {
			local = local && group[h]
		}
		if local {
			var x byte
			for _, h := range p.Helpers {
				x ^= shards[h]
			}
			return x, true
		}
	}
	data, err := g.Code.solve(p.Helpers, shards)
	if err != nil {
		return 0, false
	}
	return g.Code.Encode(data)[p.Lost], true
}

// CheckStripes proves the crash-recoverable update protocol ("stripe-
// typestate-check"): stripe states go idle → written → parity → committed;
// a crash in written or parity state must be followed by recover, which
// rolls the stripe back to idle (the update is redone from the log), and
// nothing else may follow a crash.
func (g Program) CheckStripes() error {
	next := map[string]map[string]string{
		"idle":      {"write": "written"},
		"written":   {"parity": "parity", "crash": "crashed"},
		"parity":    {"commit": "idle", "crash": "crashed"},
		"crashed":   {"recover": "idle"},
		"committed": {},
	}
	var names []string
	for s := range g.Stripes {
		names = append(names, s)
	}
	sort.Strings(names)
	for _, s := range names {
		st := "idle"
		for i, ev := range g.Stripes[s] {
			to, ok := next[st][ev]
			if !ok {
				return domains.Diagnostic(DiagCode, g.StripeSpans[s][i], "%s: stripe %s cannot %s in state %s", g.Decl, s, ev, st)
			}
			st = to
		}
		if st != "idle" {
			spans := g.StripeSpans[s]
			return domains.Diagnostic(DiagCode, spans[len(spans)-1], "%s: stripe %s ends in state %s", g.Decl, s, st)
		}
	}
	return nil
}

// Repair plans and executes the repair of each lost shard ("repair-plan-
// verify"): an LRC data or local-parity shard is rebuilt from its local
// group by XOR (locality k/l), anything else from k shards by decoding;
// the rebuilt byte must equal the original. Returns helpers per shard.
func (g Program) Repair() (map[int]int, error) {
	shards := g.Code.Encode(g.Data)
	out := map[int]int{}
	for _, plan := range g.Plans {
		lost := plan.Lost
		if lost < 0 || lost >= g.Code.N {
			return nil, domains.Diagnostic(DiagCode, g.Span, "%s: shard %d out of range", g.Decl, lost)
		}
		var helpers []int
		var got byte
		if g.Code.Kind == "lrc" && lost < g.Code.K+g.Code.Groups {
			size := g.Code.K / g.Code.Groups
			grp := lost / size
			if lost >= g.Code.K {
				grp = lost - g.Code.K
			}
			for j := grp * size; j < (grp+1)*size; j++ {
				helpers = append(helpers, j)
			}
			helpers = append(helpers, g.Code.K+grp)
			var h []int
			for _, x := range helpers {
				if x != lost {
					h = append(h, x)
					got ^= shards[x]
				}
			}
			helpers = h
		} else {
			for i := 0; i < g.Code.N && len(helpers) < g.Code.K; i++ {
				if i != lost {
					helpers = append(helpers, i)
				}
			}
			data, err := g.Code.solve(helpers, shards)
			if err != nil {
				return nil, err
			}
			got = g.Code.Encode(data)[lost]
		}
		if got != shards[lost] {
			return nil, domains.Diagnostic(DiagCode, g.Span, "%s: repair of shard %d produced %d, want %d", g.Decl, lost, got, shards[lost])
		}
		out[lost] = len(helpers)
	}
	return out, nil
}

// CheckDurability tracks cross-rack assumptions ("durability-effect-
// check"): every shard is placed, and losing any RackFail racks loses no
// more shards than the code tolerates — checked by enumerating every rack
// subset of that size and decoding the survivors.
func (g Program) CheckDurability() (int, error) {
	if len(g.Place) == 0 {
		return 0, nil // no placement stated: no rack assumption to check
	}
	racks := map[int][]int{}
	for i := range g.Code.N {
		r, ok := g.Place[i]
		if !ok {
			return 0, domains.Diagnostic(DiagCode, g.Span, "%s: shard %d unplaced", g.Decl, i)
		}
		racks[r] = append(racks[r], i)
	}
	var ids []int
	for r := range racks {
		ids = append(ids, r)
	}
	sort.Ints(ids)
	shards := g.Code.Encode(g.Data)
	checked := 0
	var rec func(start int, down map[int]bool) error
	rec = func(start int, down map[int]bool) error {
		if len(down) == g.RackFail {
			var avail []int
			for i := range g.Code.N {
				if !down[g.Place[i]] {
					avail = append(avail, i)
				}
			}
			checked++
			data, err := g.Code.solve(avail, shards)
			if err != nil {
				return domains.Diagnostic(DiagCode, g.Span, "%s: losing racks %v loses data", g.Decl, keys(down))
			}
			if string(data) != string(g.Data) {
				return domains.Diagnostic(DiagCode, g.Span, "%s: decoding after rack loss is wrong", g.Decl)
			}
			return nil
		}
		for i := start; i < len(ids); i++ {
			down[ids[i]] = true
			if err := rec(i+1, down); err != nil {
				return err
			}
			delete(down, ids[i])
		}
		return nil
	}
	return checked, rec(0, map[int]bool{})
}

func keys(m map[int]bool) []int {
	var out []int
	for k := range m {
		out = append(out, k)
	}
	sort.Ints(out)
	return out
}

// InjectFaults decodes after every erasure pattern of up to Tolerance()
// shards ("fault-inject-verify"), returning the number of patterns.
func (g Program) InjectFaults() (int, error) {
	shards := g.Code.Encode(g.Data)
	n, t := g.Code.N, g.Code.Tolerance()
	patterns := 0
	erased := make([]bool, n)
	var rec func(start, left int) error
	rec = func(start, left int) error {
		var avail []int
		for i := range n {
			if !erased[i] {
				avail = append(avail, i)
			}
		}
		patterns++
		data, err := g.Code.solve(avail, shards)
		if err != nil {
			return domains.Diagnostic(DiagCode, g.Span, "%s: %v", g.Decl, err)
		}
		if string(data) != string(g.Data) {
			return domains.Diagnostic(DiagCode, g.Span, "%s: wrong decode after erasures", g.Decl)
		}
		if left == 0 {
			return nil
		}
		for i := start; i < n; i++ {
			erased[i] = true
			if err := rec(i+1, left-1); err != nil {
				return err
			}
			erased[i] = false
		}
		return nil
	}
	return patterns, rec(0, t)
}

// Select chooses between RS and LRC for the same k and fault tolerance
// ("code-select"): cost = read·1 + repair·(helpers per repair)/k +
// overhead·(n/k), minimized; the chosen code's protocol is then enforced
// by the other passes.
func (g Program) Select() (string, map[string]int64) {
	cands := g.Candidates()
	k := g.Code.K
	cost := func(c Code) float64 {
		repair := float64(c.K)
		if c.Kind == "lrc" {
			repair = float64(c.K / c.Groups)
		}
		return g.Weights[0] + g.Weights[1]*repair/float64(k) + g.Weights[2]*float64(c.N)/float64(k)
	}
	costs := map[string]int64{"rs": int64(cost(cands["rs"]) * 1000), "lrc": int64(cost(cands["lrc"]) * 1000)}
	if cost(cands["lrc"]) < cost(cands["rs"]) {
		return "lrc", costs
	}
	return "rs", costs
}

// Candidates are the Reed–Solomon code and the LRC with the program's k
// and fault tolerance.
func (g Program) Candidates() map[string]Code {
	k := g.Code.K
	tol := g.Code.Tolerance()
	groups := 1
	for d := 2; d <= k; d++ {
		if k%d == 0 && k/d >= 2 {
			groups = d
			break
		}
	}
	return map[string]Code{
		"rs":  {Kind: "rs", K: k, N: k + tol},
		"lrc": {Kind: "lrc", K: k, Groups: groups, Globals: max(tol-1, 1), N: k + groups + max(tol-1, 1)},
	}
}

// Lower replaces the AnyCode of every program that leaves its code open
// by the code Select chooses for its workload ("code-select"): the
// argument of its `code` operation becomes ReedSolomon n k or
// LocalRepair k groups globals.
func Lower(v *domains.View, gs []Program) (core.ModuleData, map[string]any) {
	chosen := map[ir.Span]Code{}
	record := map[string]any{}
	for _, g := range gs {
		if !g.Open {
			continue
		}
		name, costs := g.Select()
		c := g.Candidates()[name]
		chosen[g.CodeSpan] = c
		record[g.Decl] = map[string]any{"code": name, "n": uint64(c.N), "k": uint64(c.K), "cost_milli": costs}
	}
	md, _ := typed.Rewrite(v.Data, func(t *core.Term) *core.Term {
		if t.Kind != core.KPerform || core.OperationName(t.Name) != "code" || core.OperationEffect(t.Name) != "Storage" || len(t.Args) != 1 {
			return t
		}
		c, ok := chosen[t.Span]
		if !ok {
			return t
		}
		nat := func(n int) *core.Term {
			return &core.Term{Kind: core.KLit, Name: "int", Text: fmt.Sprint(n), Value: uint64(n), Span: t.Span, Type: &core.Term{Kind: core.KCon, Name: "Nat"}}
		}
		var arg *core.Term
		if c.Kind == "lrc" {
			arg = typed.Apply(v, "std::storage::LocalRepair", t.Span, nat(c.K), nat(c.Groups), nat(c.Globals))
		} else {
			arg = typed.Apply(v, "std::storage::ReedSolomon", t.Span, nat(c.N), nat(c.K))
		}
		arg.Type = t.Args[0].Type
		out := *t
		out.Args = []*core.Term{arg}
		return &out
	})
	return md, record
}
