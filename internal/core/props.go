package core

// Propositions (spec §2.3 IMPREDICATIVITY). Prop is impredicative and
// proof-irrelevant; SProp is strictly so: any two inhabitants of an SProp
// type are definitionally equal (Gilbert, Cockx, Sozeau & Tabareau,
// "Definitional Proof-Irrelevance without K", POPL 2019). The evaluator
// therefore reads every variable, constant or constructor application
// whose type is an SProp proposition as the one proof value.
//
// Because proofs are irrelevant, information may not flow out of them:
// matching on a proof (or applying its recursor) may produce a value of a
// Type only for a family that admits large elimination —
//
//   - an SProp family with no constructors (False: its elimination is
//     ex falso), and
//   - a Prop family that is a syntactic subsingleton: at most one
//     constructor, each of whose fields is a proof or occurs in the
//     constructor's result indices (Eq, And, True, Acc).
//
// Every other propositional family eliminates only into propositions (its
// recursor's motive returns Prop or SProp).

// propSort reports whether a sort is Prop or SProp.
func propSort(s sortInfo) bool { return s.prop || s.sprop }

// largeElim reports whether matches on values of the family may produce
// values of a Type.
func largeElim(k *kenv, info *dataInfo) bool {
	s, err := sortOfSort(info.sort)
	if err != nil || !propSort(s) {
		return true
	}
	if s.sprop {
		return len(info.ctors) == 0
	}
	if len(info.ctors) > 1 {
		return false
	}
	for _, cn := range info.ctors {
		ci := k.ctorInfo.At(cn)
		if ci == nil {
			return false
		}
		ck := k
		for _, b := range append(append([]*Binding(nil), ci.params...), ci.locals...) {
			ck = ck.bind(b.Name, b.Type, b.Mult)
		}
		for _, f := range ci.fields {
			fs, err := inferSort(ck, f.Type)
			ck = ck.bind(f.Name, f.Type, f.Mult)
			if err == nil && propSort(fs) {
				continue
			}
			inIndex := false
			for _, i := range info.indices {
				if mentions(ci.result.Args[i], f.Name) {
					inIndex = true
				}
			}
			if !inIndex {
				return false
			}
		}
	}
	return true
}

// elimSort is the sort a family's recursor motive returns: Type when it
// eliminates into types, else its own propositional sort.
func elimSort(k *kenv, info *dataInfo) *Term {
	if largeElim(k, info) {
		return &Term{Kind: KType}
	}
	s, _ := sortOfSort(info.sort)
	return s.term()
}

// checkElimination rejects a match on a proof of a family without large
// elimination whose result is not a proposition.
func checkElimination(k *kenv, t *Term, scrutTy, result *Term) error {
	st := whnfType(k, unwrapComputation(scrutTy))
	if st == nil || st.Kind != KCon {
		return nil
	}
	info := k.data.At(st.Name)
	if info == nil || largeElim(k, info) {
		return nil
	}
	r := unwrapComputation(result)
	if r == nil || r.Kind == KCon && r.Name == "Never" {
		return nil
	}
	s, err := inferSort(k, r)
	if err != nil {
		return err
	}
	if propSort(s) {
		return nil
	}
	ds, _ := sortOfSort(info.sort)
	return typeError(t.Span, "a proof of %s (in %s) cannot be eliminated into %s, a Type: %s admits only elimination into propositions (large elimination needs a subsingleton family)", st, ds.term(), r, st.Name)
}

// spropType reports whether ty is an SProp proposition: a family in
// SProp, a variable or application of one whose type ends in SProp, or a
// Π into one.
func spropType(k *kenv, ty *Term) bool {
	t := whnfType(k, unwrapComputation(ty))
	for t != nil && t.Kind == KPi && len(t.Args) > 0 {
		t = whnfType(k, unwrapComputation(t.Args[0]))
	}
	if t == nil {
		return false
	}
	switch t.Kind {
	case KCon:
		info := k.data.At(t.Name)
		if info == nil {
			return false
		}
		s, err := sortOfSort(info.sort)
		return err == nil && s.sprop
	case KVar, KApp:
		head := t
		for head.Kind == KApp && len(head.Args) > 0 {
			head = head.Args[0]
		}
		if head.Kind != KVar {
			return false
		}
		b, ok := k.lookup(head.Name)
		if !ok {
			return false
		}
		return endsInSProp(b.Type)
	}
	return false
}

// endsInSProp reports whether a (family) type's codomain is SProp.
func endsInSProp(t *Term) bool {
	t = unwrapComputation(t)
	for t != nil && t.Kind == KPi && len(t.Args) > 0 {
		t = unwrapComputation(t.Args[0])
	}
	return t != nil && t.Kind == KSProp
}

// spropBinding reports (memoized) whether the context binding at level i
// is a proof of an SProp proposition.
func (e *evaluator) spropBinding(i int) bool {
	if v, ok := e.sprops[i]; ok {
		return v
	}
	if e.sprops == nil {
		e.sprops = map[int]bool{}
	}
	e.sprops[i] = false // a type does not mention its own binding
	b := e.k.bindings[i]
	inner := *e.k
	inner.bindings = e.k.bindings[:i]
	v := b.Type != nil && spropType(&inner, b.Type)
	e.sprops[i] = v
	return v
}

// spropGlobal reports (memoized) whether a global constant is a proof of
// an SProp proposition.
func (e *evaluator) spropGlobal(name string) bool {
	if v, ok := e.gsprops[name]; ok {
		return v
	}
	if e.gsprops == nil {
		e.gsprops = map[string]bool{}
	}
	e.gsprops[name] = false
	inner := *e.k
	inner.bindings = nil
	ty, ok := e.k.globals.Get(name)
	v := ok && ty != nil && spropType(&inner, ty)
	e.gsprops[name] = v
	return v
}

// spropValue reports whether a type value is an SProp proposition (the
// domain of a λ compared under its binder).
func (e *evaluator) spropValue(v *value) bool {
	if v == nil || e.k == nil {
		return false
	}
	switch v.kind {
	case vTyConV:
		info := e.k.data.At(v.name)
		if info == nil {
			return false
		}
		s, err := sortOfSort(info.sort)
		return err == nil && s.sprop
	case vNeu:
		if v.level >= 0 && v.level < len(e.k.bindings) {
			return endsInSProp(e.k.bindings[v.level].Type)
		}
	}
	return false
}

// spropCtor reports whether a constructor builds an SProp proposition.
func (e *evaluator) spropCtor(name string) bool {
	if e.k == nil {
		return false
	}
	info := e.k.ctorData(name)
	if info == nil {
		return false
	}
	s, err := sortOfSort(info.sort)
	return err == nil && s.sprop
}
