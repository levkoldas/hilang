package core

import (
	"errors"
	"fmt"
	"slices"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Check is the CORE admission point. It re-verifies content addressing,
// certificates, kernel typing, QTT usage, effects, grades, sessions,
// capabilities and termination before a module may proceed in the pipeline.
func Check(m ir.Module) error {
	_, err := CheckAndDecode(m, nil)
	return err
}

// CheckAndDecode admits a CORE/ELAB module and returns the checked tree.
// With a decoder, the payload and returned tree must remain immutable.
func CheckAndDecode(m ir.Module, cache *Decoder) (ModuleData, error) {
	if m.IR != ir.CORE && m.IR != ir.ELAB {
		return ModuleData{}, fmt.Errorf("core: cannot check IR layer %s", m.IR)
	}
	if got := hash.Bytes(m.Data); got != m.Hash {
		return ModuleData{}, errors.New("core: module hash does not match its payload")
	}
	var md ModuleData
	if cache == nil {
		decoded, err := DecodeData(m.Data)
		if err != nil {
			return ModuleData{}, err
		}
		md = decoded
	} else {
		decoded, err := cache.Decode(m.Data)
		if err != nil {
			return ModuleData{}, err
		}
		md = *decoded
	}
	if err := checkModule(md); err != nil {
		return ModuleData{}, err
	}
	return md, nil
}

// checkModule validates the tree without modifying it.
func checkModule(md ModuleData) error {
	var err error
	if md.Version != 1 {
		return fmt.Errorf("core: unsupported module version %d", md.Version)
	}
	env := moduleEnv(md)
	proved, err := checkCertificates(md)
	if err != nil {
		return err
	}
	functions := map[string]*Decl{}
	handlers := map[string]*Decl{}
	for i := range md.Decls {
		switch md.Decls[i].Kind {
		case "fn", "research":
			functions[md.Decls[i].Name] = &md.Decls[i]
		case "handler":
			handlers[md.Decls[i].Name] = &md.Decls[i]
		}
	}
	decls := make([]*Decl, len(md.Decls))
	for i := range md.Decls {
		decls[i] = &md.Decls[i]
	}
	if err := checkProjections(env, functions); err != nil {
		return err
	}
	proofs := newProofEnv(env, decls)
	vcs := newVCGen(env, functions)
	for i := range md.Decls {
		d := &md.Decls[i]
		k := env
		if d.Kind == "data" {
			if err := checkData(env, d); err != nil {
				return fmt.Errorf("core: %s: %w", d.Name, err)
			}
			continue
		}
		for _, b := range d.Params {
			if b.Type == nil {
				return typeError(d.Span, "parameter %s has no type", b.Name)
			}
			if err = checkType(k, b.Type); err != nil {
				return err
			}
			k = k.bind(b.Name, b.Type, b.Mult)
		}
		if d.Result != nil {
			if err = checkType(k, d.Result); err != nil {
				return err
			}
		}
		if d.Body != nil {
			if _, err = check(k, d.Body, d.Result); err != nil {
				return fmt.Errorf("core: %s: %w", d.Name, err)
			}
			if _, err = checkCoverage(env, d); err != nil {
				return fmt.Errorf("core: %s: %w", d.Name, err)
			}
			if err = checkFlow(d); err != nil {
				return fmt.Errorf("core: %s: %w", d.Name, err)
			}
			if d.Kind == "fn" || d.Kind == "research" {
				row, err := effectOf(k, d.Body, handlers)
				if err != nil {
					return fmt.Errorf("core: %s: %w", d.Name, err)
				}
				if !rowIncludes(d.Effect, row) {
					return fmt.Errorf("core: %s: body performs %s outside its row %s", d.Name, row, d.Effect)
				}
			}
		}
		if d.Kind == "handler" {
			if err = checkHandler(k, d); err != nil {
				return fmt.Errorf("core: handler %s: %w", d.Name, err)
			}
		}
		switch {
		case d.Kind == "theorem" || d.Kind == "lemma" || d.Kind == "law":
			if err = proofs.checkTheorem(d); err != nil {
				return fmt.Errorf("core: proof of %s: %w", d.Name, err)
			}
		case d.Proof != nil:
			return fmt.Errorf("core: %s %s carries a proof but states no theorem", d.Kind, d.Name)
		}
		if d.Body != nil || len(d.Clauses) != 0 {
			if err = checkVCs(vcs.declVCs(d), proved); err != nil {
				return fmt.Errorf("core: %s: %w", d.Name, err)
			}
		}
		if d.Metric != nil {
			if _, err = check(k, d.Metric, nil); err != nil {
				return err
			}
		}
		if err = checkLinearity(env, d); err != nil {
			return fmt.Errorf("core: %s: %w", d.Name, err)
		}
		if err = checkCapabilities(d, functions); err != nil {
			return fmt.Errorf("core: %s: %w", d.Name, err)
		}
		if err = checkSessionUse(d, env.protocols); err != nil {
			return fmt.Errorf("core: %s: %w", d.Name, err)
		}
		if _, err = checkTermination(env, d, functions, md.Source); err != nil {
			return fmt.Errorf("core: %s: %w", d.Name, err)
		}
		if err = checkGradeContracts(d); err != nil {
			return fmt.Errorf("core: %s: %w", d.Name, err)
		}
	}
	if _, err := Laws(md); err != nil {
		return err
	}
	for i := range md.Decls {
		if _, err := ReprOf(&md.Decls[i]); err != nil {
			return err
		}
	}
	return nil
}

func moduleEnv(md ModuleData) *kenv {
	k := &kenv{
		globals: map[string]*Term{}, effects: map[string][]*Op{},
		ctors: map[string]*Term{}, file: md.Source,
		defs: map[string]*Decl{}, data: map[string]*dataInfo{}, ctorInfo: map[string]*ctorInfo{},
	}
	for i := range md.Decls {
		if d := &md.Decls[i]; d.Kind == "fn" || d.Kind == "research" {
			k.defs[d.Name] = d
		}
	}
	protocols := map[string]*sessionType{}
	for i := range md.Decls {
		d := &md.Decls[i]
		switch d.Kind {
		case "effect":
			k.effects[d.Name] = d.Ops
		case "data":
			if err := k.registerData(d); err != nil {
				// Check reports the malformed declaration (checkData).
				for _, c := range d.Ctors {
					k.ctors[c.Name] = c.Type
					k.globals[c.Name] = c.Type
				}
			}
		case "protocol":
			for _, f := range d.Fields {
				text := sessionText(f.Type)
				if text == "" {
					text = f.Name
				}
				if s, err := parseSession(text); err == nil {
					protocols[f.Name] = s
					if _, ok := protocols[d.Name]; !ok {
						protocols[d.Name] = s
					}
				}
			}
			k.globals[d.Name] = &Term{Kind: KSess, Name: d.Name}
		case "handler":
			k.globals[d.Name] = con("Handler")
		case "measure":
			k.globals[d.Name] = con("Measure")
		default:
			k.globals[d.Name] = signatureOf(d)
		}
	}
	k.protocols = protocols
	k.registerRecursors()
	return k
}

func signatureOf(d *Decl) *Term {
	result := d.Result
	if result == nil {
		result = unitType()
	}
	for i := len(d.Params) - 1; i >= 0; i-- {
		b := d.Params[i]
		pi := &Term{Kind: KPi, Type: &Term{Kind: KType}}
		if i == len(d.Params)-1 {
			// Latent at the last argument (latentRow).
			pi.Effect, pi.Grade = d.Effect, d.Grade
		}
		pi.Binds = []*Binding{b}
		pi.Args = []*Term{result}
		result = pi
	}
	if len(d.Params) == 0 {
		result.Effect, result.Grade = d.Effect, d.Grade
	}
	return result
}

// checkCertificates replays every obligation's certificate against the
// obligation's own goal and hypotheses, and indexes the proved
// obligations by goal.
func checkCertificates(md ModuleData) (map[string][]*Obligation, error) {
	byHash := make(map[hash.Hash]*Certificate, len(md.Certificates))
	for i := range md.Certificates {
		c := &md.Certificates[i]
		if h := c.Hash(); byHash[h] == nil {
			byHash[h] = c
		}
	}
	proved := map[string][]*Obligation{}
	for i := range md.Obligations {
		o := &md.Obligations[i]
		if !o.Discharged {
			return nil, fmt.Errorf("core: obligation %d (%s) is not discharged", o.ID, o.Kind)
		}
		c := byHash[o.CertHash]
		if c == nil {
			return nil, fmt.Errorf("core: obligation %d has no matching certificate", o.ID)
		}
		if err := verifyCertificate(c, o.Goal, o.Assumptions); err != nil {
			return nil, fmt.Errorf("core: obligation %d: %w", o.ID, err)
		}
		proved[o.Goal] = append(proved[o.Goal], o)
	}
	return proved, nil
}

// checkVCs requires a proved obligation for every verification condition
// the kernel derives, proved under hypotheses that hold where it arises.
func checkVCs(vcs []VC, proved map[string][]*Obligation) error {
	for _, vc := range vcs {
		if vc.Err != nil {
			return fmt.Errorf("obligation %s cannot be stated: %w", vc.Kind, vc.Err)
		}
		allowed := make(map[string]bool, len(vc.Hyps)+2*len(vc.Ints))
		for _, h := range vc.Hyps {
			allowed[h] = true
		}
		for _, h := range rangeFacts(vc.Ints) {
			allowed[h] = true
		}
		found := false
		for _, o := range proved[vc.Goal] {
			ok := true
			for _, a := range o.Assumptions {
				if !allowed[a] {
					ok = false
					break
				}
			}
			if ok {
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("obligation %s (%s) has no certificate proved under its hypotheses", vc.Kind, vc.Goal)
		}
	}
	return nil
}

func checkGradeContracts(d *Decl) error {
	var constraints []gradeConstraint
	for _, c := range d.Contracts {
		if (c.Kind == "allocation" || c.Kind == "stack") && c.Grade != nil {
			expr, inf := gradeAffine(*c.Grade)
			if inf || expr == nil {
				return typeError(c.Span, "infinite grade bound")
			}
			constraints = append(constraints, gradeConstraint{Expr: expr, Kind: c.Kind, Span: c.Span})
		}
	}
	if len(constraints) > 0 {
		_, err := solveGrades(constraints, nil)
		return err
	}
	return nil
}

// Stats reports the obligation and proof-erasure counts recorded in a module.
func Stats(m ir.Module) (obligations, proofsErased int) {
	md, err := Decode(m)
	if err != nil {
		return 0, 0
	}
	return len(md.Obligations), int(md.ProofsErased)
}

// Diagnostics returns the diagnostics carried by a module payload.
func Diagnostics(m ir.Module) []Diagnostic {
	md, err := Decode(m)
	if err != nil {
		return nil
	}
	return append([]Diagnostic(nil), md.Diagnostics...)
}

// EraseProofs returns the module without runtime proofs. Unchanged parts
// are shared with the read-only input; neither tree may be mutated.
func EraseProofs(md ModuleData) (ModuleData, int) {
	erased := 0
	var decls []Decl
	for i := range md.Decls {
		d := &md.Decls[i]
		body := eraseTerm(d.Body, &erased)
		if body == d.Body && d.Proof == nil && d.DecreaseProof == nil {
			continue
		}
		if decls == nil {
			decls = slices.Clone(md.Decls)
		}
		if d.Proof != nil {
			erased++
		}
		if d.DecreaseProof != nil {
			erased++
		}
		decls[i].Body, decls[i].Proof, decls[i].DecreaseProof = body, nil, nil
	}
	if decls != nil {
		md.Decls = decls
	}
	md.ProofsErased += uint64(erased)
	return md, erased
}

func eraseTerm(t *Term, count *int) *Term {
	if t == nil {
		return nil
	}
	if t.Kind == KProof || t.Kind == KAssume {
		(*count)++
		return &Term{ID: t.ID, Span: t.Span, Kind: KUnit, Type: unitType()}
	}
	var args []*Term
	for i, arg := range t.Args {
		if a := eraseTerm(arg, count); a != arg {
			if args == nil {
				args = slices.Clone(t.Args)
			}
			args[i] = a
		}
	}
	var binds []*Binding
	for i, b := range t.Binds {
		if typ := eraseTerm(b.Type, count); typ != b.Type {
			if binds == nil {
				binds = slices.Clone(t.Binds)
			}
			v := *b
			v.Type = typ
			binds[i] = &v
		}
	}
	var cases []*Case
	for i, c := range t.Cases {
		if body := eraseTerm(c.Body, count); body != c.Body {
			if cases == nil {
				cases = slices.Clone(t.Cases)
			}
			v := *c
			v.Body = body
			cases[i] = &v
		}
	}
	if args == nil && binds == nil && cases == nil && t.Proof == nil {
		return t
	}
	out := *t
	out.Proof = nil
	if args != nil {
		out.Args = args
	}
	if binds != nil {
		out.Binds = binds
	}
	if cases != nil {
		out.Cases = cases
	}
	return &out
}
