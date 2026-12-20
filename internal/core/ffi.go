package core

import (
	"fmt"
	"math"
	"slices"
	"strconv"

	"hilang/internal/ir"
)

// Foreign functions (choices.md C21). A bodiless function declared
//
//	@[extern("c")] fn labs (x : CLong) : CLong ! {ffi}
//	@[extern("c", "printf"), variadic(1)] fn printInt (f : String) (n : CInt) : CInt ! {ffi}
//
// is a C function of the platform's C ABI, linked statically from an
// object or archive (hic --link). The first attribute value is the
// language ("c"), the optional second one the C symbol (the
// declaration's name otherwise); variadic(n) calls a variadic C function
// whose first n parameters are its fixed ones, each declaration being one
// prototype of the call. Its row must contain ffi: a foreign call is an
// effect the optimizer cannot see through, so every caller declares it
// up to the entry (A10). A foreign function has no body and no ensures
// clause: nothing about it is proved, and only what its C types guarantee
// is assumed.
//
// Parameter and result types map to C types exactly:
//
//	Int                               int64_t / long / any pointer as an address
//	{v : Int | -2^(n-1) ≤ v ∧ v < 2^(n-1)}   intN_t (n = 8, 16, 32)
//	{v : Int | 0 ≤ v ∧ v < 2^n}       uintN_t (n = 8, 16, 32)
//	Nat                               int64_t whose value is checked non-negative (a result)
//	Bool                              _Bool
//	Float                             double
//	String, Array T                   const char *, T * (the address of the first byte or element;
//	                                  std::ffi's byteBuffer is an Array Int C writes bytes into)
//	a structure of such scalars       the C struct of those fields, by value
//	A -> B (a parameter)              a callback with an environment: two C
//	                                  arguments, the code pointer of a C
//	                                  function R (*)(A…, void *) and its void *
//	Unit (a result)                   void
//
// Any other refinement of a foreign integer is rejected: the C type is
// the only thing known about a foreign value.

// ffiLabel is the effect of a foreign call.
const ffiLabel = "ffi"

// ForeignKind classifies a value crossing the C boundary.
type ForeignKind uint8

const (
	ForeignVoid ForeignKind = iota
	ForeignInt
	ForeignBool
	ForeignDouble
	ForeignPointer
	ForeignStruct
	ForeignClosure
)

// ForeignType is the C type of one parameter or result of a foreign
// function.
type ForeignType struct {
	Kind ForeignKind
	// ForeignInt: the C width in bits (8, 16, 32 or 64) and signedness;
	// NonNegative: a Nat result, checked at run time.
	Bits        int
	Signed      bool
	NonNegative bool
	// ForeignPointer: Array is set for an array (the address of its
	// first element), else a string (of its first byte).
	Array bool
	// ForeignStruct: the structure's constructor and its fields.
	Ctor   string
	Fields []ForeignType
	// ForeignClosure: the callback's parameters and result.
	Params []ForeignType
	Result *ForeignType
}

// ForeignDecl is the C signature of a foreign function.
type ForeignDecl struct {
	Symbol string
	// Variadic is the number of fixed parameters of a variadic C
	// function; −1 when the function is not variadic.
	Variadic int
	Params   []ForeignType
	Result   ForeignType
}

// ForeignAttr is the C symbol an @[extern("c" …)] declaration names and
// its variadic(n) count (−1 without one); ok is false for any other
// declaration.
func ForeignAttr(d *Decl) (symbol string, variadic int, ok bool, err error) {
	variadic = -1
	// The registry admits extern(c) and extern(c, sym), and variadic(n).
	if args, has := d.Attr("extern"); has {
		symbol, ok = d.Name, true
		if len(args) == 2 {
			symbol = args[1]
		}
	}
	if args, has := d.Attr("variadic"); has {
		if variadic, err = strconv.Atoi(args[0]); err != nil {
			return "", -1, false, fmt.Errorf("@[variadic(%s)]: %w", args[0], err)
		}
	}
	if ok && !validCSymbol(symbol) {
		return "", -1, false, fmt.Errorf("@[extern]: %q is not a C identifier", symbol)
	}
	if variadic >= 0 && !ok {
		return "", -1, false, fmt.Errorf("@[variadic] applies to a foreign (@[extern(\"c\")]) function")
	}
	if ok && variadic > len(d.Params) {
		return "", -1, false, fmt.Errorf("@[variadic(%d)]: %s has only %d parameters", variadic, d.Name, len(d.Params))
	}
	return symbol, variadic, ok, nil
}

// IsForeign reports whether d is a foreign function declaration.
func IsForeign(d *Decl) bool {
	_, _, ok, err := ForeignAttr(d)
	return ok && err == nil
}

// CExportAttr is the C symbol an @[export("c", sym)] function is
// exported under (its name without sym): a C-callable function that runs
// it, a global symbol of the program's object that linked C code calls.
// ok is false for any other declaration.
func CExportAttr(d *Decl) (symbol string, ok bool, err error) {
	// A bare @[export] is a component export (domains/lang); the registry
	// admits export(c) and export(c, sym) besides.
	args, has := d.Attr("export")
	if !has || len(args) == 0 {
		return "", false, nil
	}
	symbol = d.Name
	if len(args) == 2 {
		symbol = args[1]
	}
	if !validCSymbol(symbol) {
		return "", false, fmt.Errorf("@[export]: %q is not a C identifier", symbol)
	}
	return symbol, true, nil
}

func validCSymbol(s string) bool {
	if s == "" {
		return false
	}
	for i, r := range s {
		ok := r == '_' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || i > 0 && r >= '0' && r <= '9'
		if !ok {
			return false
		}
	}
	return true
}

// StructFields gives a structure's constructor and field types by the
// structure's name.
type StructFields func(name string) (ctor string, fields []*Term, ok bool)

// ForeignOf is the C signature of the foreign function d.
func ForeignOf(d *Decl, structs StructFields) (*ForeignDecl, error) {
	symbol, variadic, ok, err := ForeignAttr(d)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("%s is not a foreign function", d.Name)
	}
	fd := &ForeignDecl{Symbol: symbol, Variadic: variadic}
	for _, p := range d.Params {
		if p == nil {
			continue
		}
		t, err := foreignType(p.Type, structs, false, true)
		if err != nil {
			return nil, fmt.Errorf("parameter %s: %w", p.Name, err)
		}
		if variadic >= 0 && len(fd.Params) >= variadic && (t.Kind == ForeignStruct || t.Kind == ForeignClosure) {
			return nil, fmt.Errorf("parameter %s: a variadic argument is a scalar or a pointer", p.Name)
		}
		fd.Params = append(fd.Params, t)
	}
	if fd.Result, err = foreignType(d.Result, structs, true, true); err != nil {
		return nil, fmt.Errorf("result: %w", err)
	}
	return fd, nil
}

// CallbackSignature is the C signature of a HILANG function C code calls
// (a c_function argument): scalars and pointers only.
func CallbackSignature(d *Decl, structs StructFields) (*ForeignDecl, error) {
	fd := &ForeignDecl{Symbol: d.Name, Variadic: -1}
	for _, p := range d.Params {
		if p == nil {
			continue
		}
		t, err := foreignType(p.Type, structs, false, false)
		if err != nil {
			return nil, fmt.Errorf("parameter %s: %w", p.Name, err)
		}
		fd.Params = append(fd.Params, t)
	}
	var err error
	if fd.Result, err = foreignType(d.Result, structs, true, false); err != nil {
		return nil, fmt.Errorf("result: %w", err)
	}
	return fd, nil
}

// cIntRanges are the C integer types a refinement may name.
var cIntRanges = []struct {
	bits   int
	signed bool
}{{8, true}, {8, false}, {16, true}, {16, false}, {32, true}, {32, false}}

// foreignType classifies t as the C type of a parameter or (result) a
// result. aggregates admits structures and callbacks: a C function's
// signature has them, a callback's does not.
func foreignType(t *Term, structs StructFields, result, aggregates bool) (ForeignType, error) {
	t = unwrapComputation(t)
	if t == nil {
		return ForeignType{}, fmt.Errorf("has no type")
	}
	switch t.Kind {
	case KUnit:
		if result {
			return ForeignType{Kind: ForeignVoid}, nil
		}
	case KCon:
		switch {
		case t.Name == "Int" && len(t.Args) == 0:
			return ForeignType{Kind: ForeignInt, Bits: 64, Signed: true}, nil
		case t.Name == "Nat" && len(t.Args) == 0:
			return ForeignType{Kind: ForeignInt, Bits: 64, Signed: true, NonNegative: result}, nil
		case t.Name == "Bool" && len(t.Args) == 0:
			return ForeignType{Kind: ForeignBool}, nil
		case t.Name == "Float" && len(t.Args) == 0:
			return ForeignType{Kind: ForeignDouble}, nil
		case t.Name == "Unit" && len(t.Args) == 0 && result:
			return ForeignType{Kind: ForeignVoid}, nil
		case t.Name == "String" && len(t.Args) == 0 && !result:
			return ForeignType{Kind: ForeignPointer}, nil
		case t.Name == "Array" && len(t.Args) == 1 && !result:
			// An array's elements are 64-bit words: int64_t (or double)
			// to C.
			if et, err := foreignType(t.Args[0], structs, false, false); err != nil || et.Kind != ForeignDouble && (et.Kind != ForeignInt || et.Bits != 64) {
				return ForeignType{}, fmt.Errorf("%s: an array C reads holds Int, Nat or Float (its elements are int64_t or double)", t)
			}
			return ForeignType{Kind: ForeignPointer, Array: true}, nil
		}
		if ctor, fields, ok := structs(t.Name); ok && aggregates {
			st := ForeignType{Kind: ForeignStruct, Ctor: ctor}
			if len(fields) == 0 {
				return ForeignType{}, fmt.Errorf("structure %s has no fields: C has no empty structs", t.Name)
			}
			for i, f := range fields {
				ft, err := foreignType(f, structs, false, false)
				if err != nil {
					return ForeignType{}, fmt.Errorf("structure %s field %d: %w", t.Name, i+1, err)
				}
				if ft.Kind == ForeignPointer {
					return ForeignType{}, fmt.Errorf("structure %s field %d: a field is a scalar (an address is an Int)", t.Name, i+1)
				}
				st.Fields = append(st.Fields, ft)
			}
			return st, nil
		}
	case KRefine:
		if len(t.Args) == 1 {
			if base := unwrapComputation(t.Args[0]); base != nil && base.Kind == KCon && (base.Name == "Int" || base.Name == "Nat") && len(base.Args) == 0 {
				lo, hi, ok := refinementInterval(t)
				if ok && base.Name == "Nat" {
					lo = max(lo, 0)
				}
				switch {
				case !ok:
				case lo == math.MinInt64 && hi == math.MaxInt64:
					return ForeignType{Kind: ForeignInt, Bits: 64, Signed: true}, nil
				case lo == 0 && hi == math.MaxInt64:
					return ForeignType{Kind: ForeignInt, Bits: 64, Signed: true, NonNegative: result}, nil
				}
				if ok {
					for _, r := range cIntRanges {
						rlo, rhi := int64(0), int64(1)<<r.bits-1
						if r.signed {
							rlo, rhi = -int64(1)<<(r.bits-1), int64(1)<<(r.bits-1)-1
						}
						if lo == rlo && hi == rhi {
							return ForeignType{Kind: ForeignInt, Bits: r.bits, Signed: r.signed}, nil
						}
					}
				}
				return ForeignType{}, fmt.Errorf("%s is not a C integer type: refine Int to exactly the range of one of int8_t … uint32_t and check other properties in HILANG", t)
			}
		}
	case KPi:
		if result || !aggregates {
			break
		}
		cb := ForeignType{Kind: ForeignClosure}
		cur := t
		for cur != nil && cur.Kind == KPi && len(cur.Binds) > 0 && len(cur.Args) > 0 {
			for _, b := range cur.Binds {
				if b.Mult == ir.Erased {
					return ForeignType{}, fmt.Errorf("a callback is monomorphic")
				}
				pt, err := foreignType(b.Type, structs, false, false)
				if err != nil {
					return ForeignType{}, fmt.Errorf("callback parameter: %w", err)
				}
				cb.Params = append(cb.Params, pt)
			}
			cur = unwrapComputation(cur.Args[0])
		}
		rt, err := foreignType(cur, structs, true, false)
		if err != nil {
			return ForeignType{}, fmt.Errorf("callback result: %w", err)
		}
		if len(cb.Params) == 0 {
			return ForeignType{}, fmt.Errorf("a callback takes at least one argument")
		}
		cb.Result = &rt
		return cb, nil
	}
	return ForeignType{}, fmt.Errorf("%s has no C counterpart", t)
}

// refinementInterval reads a refinement {v : Int | φ} whose φ is a
// conjunction of bounds on v as the interval [lo, hi] it denotes.
func refinementInterval(t *Term) (lo, hi int64, ok bool) {
	lo, hi = math.MinInt64, math.MaxInt64
	v := t.Name
	if v == "" {
		v = "v"
	}
	var walk func(f *Formula) bool
	walk = func(f *Formula) bool {
		if f == nil {
			return true
		}
		switch f.Kind {
		case FormTrue:
			return true
		case FormAnd:
			for _, a := range f.Args {
				if !walk(a) {
					return false
				}
			}
			return true
		case FormAtom:
			d, err := linSub(f.Left, f.Right)
			if err != nil || len(d.Coeff) != 1 {
				return false
			}
			a, has := d.Coeff[v]
			if !has || a != 1 && a != -1 {
				return false
			}
			// a·v + c ⋈ 0
			c := d.Const
			comp := f.Comp
			if a == -1 {
				// −v + c ⋈ 0  ⇔  v − c ⋈' 0 with the comparison mirrored.
				c = -c
				comp = map[CompOp]CompOp{CompLe: CompGe, CompLt: CompGt, CompGe: CompLe, CompGt: CompLt, CompEq: CompEq, CompNe: CompNe}[comp]
			}
			// v + c ⋈ 0, i.e. v ⋈ −c
			b := -c
			switch comp {
			case CompGe:
				lo = max(lo, b)
			case CompGt:
				lo = max(lo, b+1)
			case CompLe:
				hi = min(hi, b)
			case CompLt:
				hi = min(hi, b-1)
			case CompEq:
				lo, hi = max(lo, b), min(hi, b)
			default:
				return false
			}
			return true
		}
		return false
	}
	if !walk(t.Formula) {
		return 0, 0, false
	}
	return lo, hi, true
}

// kernelStructs reads structures from the kernel's data table.
func kernelStructs(k *kenv) StructFields {
	return func(name string) (string, []*Term, bool) {
		di := k.data.At(name)
		if di == nil || !di.structure || di.class || len(di.ctors) != 1 || len(di.params) != 0 || len(di.indices) != 0 {
			return "", nil, false
		}
		ci := k.ctorInfo.At(di.ctors[0])
		if ci == nil {
			return "", nil, false
		}
		fields := make([]*Term, len(ci.fields))
		for i, f := range ci.fields {
			fields[i] = f.Type
		}
		return ci.name, fields, true
	}
}

// ModuleStructs reads structures from md's declarations (after
// monomorphization: no parameters remain).
func ModuleStructs(md ModuleData) StructFields {
	byName := map[string]*Decl{}
	for i := range md.Decls {
		if d := &md.Decls[i]; d.Kind == "data" {
			byName[d.Name] = d
		}
	}
	return func(name string) (string, []*Term, bool) {
		d := byName[name]
		if d == nil || len(d.Ctors) != 1 || !slices.Contains(d.Modifiers, "structure") {
			return "", nil, false
		}
		var fields []*Term
		for t := d.Ctors[0].Type; t != nil && t.Kind == KPi && len(t.Binds) > 0 && len(t.Args) > 0; t = t.Args[0] {
			for _, b := range t.Binds {
				fields = append(fields, b.Type)
			}
		}
		return d.Ctors[0].Name, fields, true
	}
}

// checkForeign is the kernel's well-formedness of a foreign function
// declaration, and of every c_function in a body: its argument is a
// top-level function C can call.
func checkForeign(k *kenv, d *Decl) error {
	symbol, _, foreign, err := ForeignAttr(d)
	if err != nil {
		return err
	}
	if foreign {
		switch {
		case d.Kind != "fn":
			return fmt.Errorf("@[extern] declares a function, not a %s", d.Kind)
		case d.Body != nil:
			return fmt.Errorf("foreign function %s (C %s) has a body: its code is the linked C object's", d.Name, symbol)
		case !slices.Contains(d.Effect.Labels, ffiLabel):
			return fmt.Errorf("foreign function %s must declare the effect %s in its row (! {%s})", d.Name, ffiLabel, ffiLabel)
		}
		for _, c := range d.Contracts {
			if c != nil && c.Kind == "ensures" {
				return fmt.Errorf("foreign function %s: an ensures clause would be an unchecked assumption about C code; refine its C result in a HILANG wrapper", d.Name)
			}
		}
		if _, err := ForeignOf(d, kernelStructs(k)); err != nil {
			return fmt.Errorf("foreign function %s: %w", d.Name, err)
		}
	}
	if _, exported, err := CExportAttr(d); err != nil {
		return err
	} else if exported {
		if foreign || d.Kind != "fn" || d.Body == nil {
			return fmt.Errorf("@[export(\"c\")] %s: only a function with a body is exported to C", d.Name)
		}
		if err := checkCCallable(k, d); err != nil {
			return fmt.Errorf("@[export(\"c\")] %s: %w", d.Name, err)
		}
	}
	var cerr error
	scan := freeNameScan{out: map[string]bool{}, bound: map[string]int{}}
	for _, p := range d.Params {
		if p != nil {
			scan.shift(p.Name, 1)
		}
	}
	scan.term = func(t *Term, bound map[string]int) {
		if cerr != nil {
			return
		}
		if name, ok := CFunctionTarget(t); ok {
			if bound[name] > 0 {
				cerr = fmt.Errorf("%s %s: the argument is a top-level function, not a local value", CFunctionBuiltin, name)
			} else {
				cerr = checkCallbackTarget(k, name)
			}
		} else if t.Kind == KApp && len(t.Args) > 0 && t.Args[0].Kind == KVar && t.Args[0].Name == CFunctionBuiltin && bound[CFunctionBuiltin] == 0 && k.defs.At(CFunctionBuiltin) == nil {
			cerr = fmt.Errorf("%s takes the name of a top-level function", CFunctionBuiltin)
		}
	}
	scan.walk(d.Body)
	return cerr
}

// CFunctionBuiltin is the builtin `c_function f`: the address of a C
// function that runs the top-level HILANG function f, for C code to call
// (a callback without an environment).
const CFunctionBuiltin = "c_function"

// CFunctionTarget is the function a c_function application names.
func CFunctionTarget(t *Term) (string, bool) {
	if t == nil || t.Kind != KApp || len(t.Args) < 2 || t.Args[0].Kind != KVar || t.Args[0].Name != CFunctionBuiltin {
		return "", false
	}
	f := t.Args[len(t.Args)-1]
	if f.Kind != KVar {
		return "", false
	}
	return f.Name, true
}

func checkCallbackTarget(k *kenv, name string) error {
	d := k.defs.At(name)
	if d == nil || d.Kind != "fn" || d.Body == nil {
		return fmt.Errorf("%s %s: %s is not a function with a body", CFunctionBuiltin, name, name)
	}
	if len(d.Params) == 0 {
		return fmt.Errorf("%s %s: a C callback takes at least one argument", CFunctionBuiltin, name)
	}
	if err := checkCCallable(k, d); err != nil {
		return fmt.Errorf("%s %s: %w", CFunctionBuiltin, name, err)
	}
	return nil
}

// checkCCallable checks that C code can call d: it is monomorphic and
// its signature is C scalars and pointers.
func checkCCallable(k *kenv, d *Decl) error {
	for _, p := range d.Params {
		if p != nil && p.Mult == ir.Erased {
			return fmt.Errorf("a function C calls is monomorphic (parameter %s is erased)", p.Name)
		}
	}
	_, err := CallbackSignature(d, kernelStructs(k))
	return err
}
