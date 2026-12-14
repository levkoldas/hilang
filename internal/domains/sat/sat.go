// Package sat is a small CDCL-free DPLL SAT solver with unit propagation and
// a most-occurrences branching heuristic, used by domain passes that need
// SAT-backed certificates. Variables are 1..N; a literal is ±variable.
package sat

// Formula is a CNF formula.
type Formula struct {
	Vars    int
	Clauses [][]int
}

// NewVar allocates a variable.
func (f *Formula) NewVar() int {
	f.Vars++
	return f.Vars
}

// Add appends a clause.
func (f *Formula) Add(lits ...int) { f.Clauses = append(f.Clauses, append([]int(nil), lits...)) }

// AtMostOne adds the pairwise at-most-one constraint.
func (f *Formula) AtMostOne(lits []int) {
	for i := range lits {
		for j := i + 1; j < len(lits); j++ {
			f.Add(-lits[i], -lits[j])
		}
	}
}

// Satisfies checks an assignment (index = variable, true/false).
func (f *Formula) Satisfies(assign []bool) bool {
	for _, c := range f.Clauses {
		ok := false
		for _, l := range c {
			v := l
			if v < 0 {
				v = -v
			}
			if v < len(assign) && assign[v] == (l > 0) {
				ok = true
				break
			}
		}
		if !ok {
			return false
		}
	}
	return true
}

// Solve returns a satisfying assignment or false. DPLL visits only the
// clauses affected by each assignment and keeps the most-occurrences
// heuristic, breaking ties by variable index and trying true first.
func (f *Formula) Solve() ([]bool, bool) {
	if len(f.Clauses) == 0 {
		out := make([]bool, f.Vars+1)
		for v := 1; v < len(out); v++ {
			out[v] = true
		}
		return out, true
	}
	s := dpll{
		clauses:     f.Clauses,
		vars:        f.Vars,
		unsatisfied: len(f.Clauses),
		value:       make([]int8, f.Vars+1),
		count:       make([]int, f.Vars+1),
		state:       make([]clauseState, len(f.Clauses)),
		trail:       make([]int, 0, min(f.Vars, len(f.Clauses))),
		offsets:     make([]int, 2*f.Vars+2),
	}
	for i, c := range f.Clauses {
		switch len(c) {
		case 0:
			return nil, false
		case 1:
			s.units = append(s.units, i)
		}
		s.state[i].notFalse = len(c)
		for _, l := range c {
			s.offsets[f.Vars+l]++
			s.count[variable(l)]++
		}
	}
	// Index clauses by signed literal, including repeated occurrences.
	// Fill backward so cumulative ends become starts in place.
	total := 0
	for i, n := range s.offsets {
		total += n
		s.offsets[i] = total
	}
	s.clausesByLit = make([]int, total)
	for i := len(f.Clauses) - 1; i >= 0; i-- {
		for _, l := range f.Clauses[i] {
			j := f.Vars + l
			s.offsets[j]--
			s.clausesByLit[s.offsets[j]] = i
		}
	}
	if !s.search() {
		return nil, false
	}
	out := make([]bool, len(s.value))
	for v := 1; v < len(out); v++ {
		// Once every clause is satisfied, the old search would only
		// make true decisions for the remaining variables.
		out[v] = s.value[v] >= 0
	}
	return out, true
}

type clauseState struct {
	notFalse int // unknown or true literal occurrences
	trueLits int
}

type dpll struct {
	clauses      [][]int
	vars         int
	unsatisfied  int
	offsets      []int
	clausesByLit []int
	value        []int8 // 0 unknown, 1 true, -1 false
	count        []int  // occurrences in unsatisfied clauses
	state        []clauseState
	trail        []int // signed assignments, in order
	units        []int // pending unit or conflicting clauses
}

func variable(l int) int {
	if l < 0 {
		return -l
	}
	return l
}

func (s *dpll) occurrences(l int) []int {
	i := s.vars + l
	return s.clausesByLit[s.offsets[i]:s.offsets[i+1]]
}

func (s *dpll) assign(l int) {
	v := variable(l)
	if l > 0 {
		s.value[v] = 1
	} else {
		s.value[v] = -1
	}
	s.trail = append(s.trail, l)
	// An assigned variable is never a branch candidate, so its weight
	// can still count occurrences until a clause becomes satisfied.
	for _, c := range s.occurrences(l) {
		st := &s.state[c]
		if st.trueLits == 0 {
			s.unsatisfied--
			for _, x := range s.clauses[c] {
				s.count[variable(x)]--
			}
		}
		st.trueLits++
	}
	for _, c := range s.occurrences(-l) {
		st := &s.state[c]
		st.notFalse--
		if st.trueLits == 0 && st.notFalse <= 1 {
			s.units = append(s.units, c)
		}
	}
}

func (s *dpll) undo(mark int) {
	for i := len(s.trail) - 1; i >= mark; i-- {
		l := s.trail[i]
		s.value[variable(l)] = 0
		for _, c := range s.occurrences(-l) {
			s.state[c].notFalse++
		}
		for _, c := range s.occurrences(l) {
			st := &s.state[c]
			st.trueLits--
			if st.trueLits == 0 {
				s.unsatisfied++
				for _, x := range s.clauses[c] {
					s.count[variable(x)]++
				}
			}
		}
	}
	s.trail = s.trail[:mark]
}

func (s *dpll) propagate() bool {
	for len(s.units) > 0 {
		last := len(s.units) - 1
		c := s.units[last]
		s.units = s.units[:last]
		st := s.state[c]
		if st.trueLits != 0 {
			continue // another unit already satisfied it
		}
		if st.notFalse == 0 {
			s.units = s.units[:0]
			return false
		}
		for _, l := range s.clauses[c] {
			if s.value[variable(l)] == 0 {
				s.assign(l)
				break
			}
		}
	}
	return true
}

// A failed search leaves its assignments on the trail for its caller to undo.
func (s *dpll) search() bool {
	if !s.propagate() {
		return false
	}
	if s.unsatisfied == 0 {
		return true
	}
	best, weight := 0, 0
	for v := 1; v < len(s.count); v++ {
		if s.value[v] == 0 && s.count[v] > weight {
			best, weight = v, s.count[v]
		}
	}
	mark := len(s.trail)
	s.assign(best)
	if s.search() {
		return true
	}
	s.undo(mark)
	s.assign(-best)
	return s.search()
}
