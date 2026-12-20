package core

import (
	"errors"
	"fmt"
	"sync"

	"hilang/internal/core/track"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Check is the CORE admission point. It re-verifies content addressing,
// certificates, kernel typing, QTT usage, effects, grades, sessions,
// capabilities and termination before a module may proceed in the pipeline.
func Check(m ir.Module) error {
	if m.IR == ir.CORE || m.IR == ir.ELAB {
		if _, ok := admitted.Load(m.Hash); ok && hash.Bytes(m.Data) == m.Hash {
			return nil
		}
	}
	_, err := CheckAndDecode(m, nil)
	return err
}

// CheckAndDecode admits a CORE/ELAB module and returns the checked tree.
// With a decoder, the returned tree is shared and must remain immutable.
//
// Admission is a deterministic function of the payload's bytes, so a
// payload this process's kernel admitted before (the same content address,
// verified against the bytes here) is admitted again without repeating the
// check: the pass pipeline re-admits the module after every pass, most of
// which leave it unchanged. Nothing outside the process stands in for a
// check, and any changed byte is a new payload, checked in full.
func CheckAndDecode(m ir.Module, cache *Decoder) (ModuleData, error) {
	if m.IR != ir.CORE && m.IR != ir.ELAB {
		return ModuleData{}, fmt.Errorf("core: cannot check IR layer %s", m.IR)
	}
	if got := hash.Bytes(m.Data); got != m.Hash {
		return ModuleData{}, errors.New("core: module hash does not match its payload")
	}
	var md ModuleData
	var digests []hash.Hash
	if cache == nil {
		decoded, err := DecodeData(m.Data)
		if err != nil {
			return ModuleData{}, err
		}
		md = decoded
	} else {
		decoded, err := cache.decodeAddressed(m.Data, m.Hash) // verified above
		if err != nil {
			return ModuleData{}, err
		}
		md = *decoded
		if _, ok := admitted.Load(m.Hash); !ok {
			digests = cache.declDigests()
		}
	}
	if _, ok := admitted.Load(m.Hash); ok {
		return md, nil
	}
	if err := checkModuleWith(md, digests, nil); err != nil {
		return ModuleData{}, err
	}
	admitted.Store(m.Hash, struct{}{})
	return md, nil
}

// admitted holds the content addresses of the payloads this process's
// kernel admitted.
var admitted sync.Map // hash.Hash → struct{}

// checkModule validates the tree without modifying it.
func checkModule(md ModuleData) error { return checkModuleWith(md, nil, nil) }

// checkModuleWith is checkModule given the content digests of md's
// declarations (one per declaration, from the decoder) or nil. With
// digests, a declaration admitted before in an environment that agrees on
// everything its check read is not checked again (declmemo.go). With
// cert, the run certifies md (certifyAdmission) instead of admitting it.
func checkModuleWith(md ModuleData, digests []hash.Hash, cert *certification) error {
	var err error
	if md.Version != 1 {
		return fmt.Errorf("core: unsupported module version %d", md.Version)
	}
	var prints *declPrints
	if digests != nil {
		prints = newDeclPrints(md, digests)
	}
	sp := prints.sp()
	env := moduleEnvWith(md, prints)
	proved, err := checkCertificates(md, sp)
	if err != nil {
		return err
	}
	env.oracle = &oracle{proved: proved}
	if cert != nil {
		env.oracle.search = cert.search
	}
	declFP := termPrintDecl(prints)
	functions := newTable(sp, tableFunctions, declFP)
	handlers := newTable(sp, tableHandlers, declFP)
	for i := range md.Decls {
		switch md.Decls[i].Kind {
		case "fn":
			functions.Set(md.Decls[i].Name, &md.Decls[i])
		case "handler":
			handlers.Set(md.Decls[i].Name, &md.Decls[i])
		}
	}
	decls := make([]*Decl, len(md.Decls))
	for i := range md.Decls {
		decls[i] = &md.Decls[i]
	}
	if err := checkProjections(env, functions); err != nil {
		return err
	}
	proofs := newProofEnvWith(env, decls, prints)
	decreases := &decreaseProofs{env: proofs}
	if cert != nil {
		decreases.propose = cert.propose
	}
	model, err := newByteModel(md.Decls, sp, env.oracle)
	if err != nil {
		return err
	}
	consts := moduleConstants(functions, sp)
	unique := uniqueTable(md, sp)
	vcs := newVCGen(env, functions)
	checkDecl := func(d *Decl) error {
		k := env
		if d.Kind == "data" {
			if err := checkData(env, d); err != nil {
				return fmt.Errorf("core: %s: %w", d.Name, err)
			}
			if err := proofs.checkClassData(d); err != nil {
				return err
			}
			return nil
		}
		if d.Kind == "protocol" {
			if err := checkSessionProtocol(env, d); err != nil {
				return fmt.Errorf("core: %s: %w", d.Name, err)
			}
			return nil
		}
		for _, b := range d.Params {
			if b.Type == nil {
				return typeError(d.Span, "parameter %s has no type", b.Name)
			}
			if err := checkType(k, b.Type); err != nil {
				return err
			}
			k = k.bind(b.Name, b.Type, b.Mult)
		}
		if d.Result != nil {
			if err := checkType(k, d.Result); err != nil {
				return err
			}
		}
		if d.Body != nil {
			if _, err := check(k, d.Body, d.Result); err != nil {
				return fmt.Errorf("core: %s: %w", d.Name, err)
			}
			if _, err := checkCoverage(env, d); err != nil {
				return fmt.Errorf("core: %s: %w", d.Name, err)
			}
			if err := checkFlow(env, d); err != nil {
				return fmt.Errorf("core: %s: %w", d.Name, err)
			}
			if d.Kind == "fn" {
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
			if err := checkHandler(k, d); err != nil {
				return fmt.Errorf("core: handler %s: %w", d.Name, err)
			}
		}
		switch {
		case d.Kind == "theorem" || d.Kind == "lemma":
			if err := proofs.checkTheorem(d); err != nil {
				return fmt.Errorf("core: proof of %s: %w", d.Name, err)
			}
		case d.Proof != nil:
			return fmt.Errorf("core: %s %s carries a proof but states no theorem", d.Kind, d.Name)
		}
		if hasModifier(d, "instance") {
			if err := proofs.checkInstanceLaws(d); err != nil {
				return err
			}
		}
		if err := checkClassConstruction(env, d); err != nil {
			return err
		}
		if d.Body != nil || len(d.Clauses) != 0 {
			if err := checkVCs(vcs.declVCs(d), proved); err != nil {
				return fmt.Errorf("core: %s: %w", d.Name, err)
			}
		}
		if d.Metric != nil {
			if _, err := check(k, d.Metric, nil); err != nil {
				return err
			}
		}
		if err := checkLinearity(env, d); err != nil {
			return fmt.Errorf("core: %s: %w", d.Name, err)
		}
		if err := checkUniqueness(env, d, unique); err != nil {
			return fmt.Errorf("core: %s: %w", d.Name, err)
		}
		if err := checkCapabilities(env, d); err != nil {
			return fmt.Errorf("core: %s: %w", d.Name, err)
		}
		if err := checkSessionUse(env, d); err != nil {
			return fmt.Errorf("core: %s: %w", d.Name, err)
		}
		if _, err := checkTermination(env, d, functions, md.Source, decreases); err != nil {
			return fmt.Errorf("core: %s: %w", d.Name, err)
		}
		if err := checkContracts(env, d, functions, model, consts, unique, md.Source); err != nil {
			return fmt.Errorf("core: %s: %w", d.Name, err)
		}
		return nil
	}
	for i := range md.Decls {
		if prints == nil {
			if err := checkDecl(&md.Decls[i]); err != nil {
				return err
			}
			continue
		}
		if prints.admitted(i, md.Source) {
			continue
		}
		sp.Begin()
		if err := checkDecl(&md.Decls[i]); err != nil {
			sp.Abort()
			return err
		}
		deps := sp.End()
		// A certifying run's search settled what admission must find
		// recorded: its checks admit nothing.
		if cert == nil {
			prints.admit(i, md.Source, deps)
		}
	}
	if _, err := Laws(md); err != nil {
		return err
	}
	for i := range md.Decls {
		if _, err := reprOf(&md.Decls[i], env.oracle); err != nil {
			return err
		}
	}
	return nil
}

// termPrintDecl fingerprints tables of the module's declarations.
func termPrintDecl(p *declPrints) func(string, *Decl) track.Fingerprint {
	if p == nil {
		return nil
	}
	return p.decl
}

// moduleEnv is the kernel context of md's declarations outside admission:
// its oracle proves by search (searchingOracle).
func moduleEnv(md ModuleData) *kenv {
	k := moduleEnvWith(md, nil)
	k.oracle = searchingOracle()
	return k
}

// moduleEnvWith is moduleEnv with tables tracked in prints' space (none
// when prints is nil).
func moduleEnvWith(md ModuleData, p *declPrints) *kenv {
	sp := p.sp()
	var declFP func(string, *Decl) track.Fingerprint
	var dataFP func(string, *dataInfo) track.Fingerprint
	var ctorFP func(string, *ctorInfo) track.Fingerprint
	var rolesFP func(string, []*protocolRole) track.Fingerprint
	if p != nil {
		declFP, dataFP, ctorFP, rolesFP = p.decl, p.dataInfo, p.ctorInfo, p.roles
	}
	k := &kenv{
		globals: newTable(sp, tableGlobals, termPrint), effects: newTable(sp, tableEffects, opsPrint),
		ctors: newTable(sp, tableCtors, termPrint), protocols: newTable(sp, tableProtocols, rolesFP),
		file: md.Source, defs: newTable(sp, tableDefs, declFP),
		data: newTable(sp, tableData, dataFP), ctorInfo: newTable(sp, tableCtorInfo, ctorFP),
		native: newTable(sp, tableNative, boolPrint),
	}
	for i := range md.Decls {
		if d := &md.Decls[i]; d.Kind == "fn" {
			k.defs.Set(d.Name, d)
		}
	}
	for i := range md.Decls {
		d := &md.Decls[i]
		switch d.Kind {
		case "effect":
			k.effects.Set(d.Name, d.Ops)
			if d.HasAttr("native") {
				k.native.Set(d.Name, true)
			}
		case "data":
			if err := k.registerData(d); err != nil {
				// Check reports the malformed declaration (checkData).
				for _, c := range d.Ctors {
					k.ctors.Set(c.Name, c.Type)
					k.globals.Set(c.Name, c.Type)
				}
			}
		case "protocol":
			k.globals.Set(d.Name, &Term{Kind: KSess, Name: d.Name})
		case "handler":
			k.globals.Set(d.Name, con("Handler"))
		case "measure":
			k.globals.Set(d.Name, con("Measure"))
		default:
			k.globals.Set(d.Name, signatureOf(d))
		}
	}
	for role, rs := range registerProtocols(md) {
		k.protocols.Set(role, rs)
	}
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
func checkCertificates(md ModuleData, sp *track.Space) (*track.Table[[]*Obligation], error) {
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
	out := newTable(sp, tableProved, obligationsPrint)
	for goal, os := range proved {
		out.Set(goal, os)
	}
	return out, nil
}

// checkVCs requires a proved obligation for every verification condition
// the kernel derives, proved under hypotheses that hold where it arises.
// Certification does not prove them: their producers do (the elaborator,
// Recertify).
func checkVCs(vcs []VC, proved *track.Table[[]*Obligation]) error {
	for _, vc := range vcs {
		if vc.Err != nil {
			return fmt.Errorf("obligation %s cannot be stated: %w", vc.Kind, vc.Err)
		}
		if !covered(proved, vc.Goal, vc.Hyps, vc.Ints) {
			return fmt.Errorf("obligation %s (%s) has no certificate proved under its hypotheses", vc.Kind, vc.Goal)
		}
	}
	return nil
}
