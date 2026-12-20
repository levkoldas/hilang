package core

import "hilang/internal/ir"

// Built-in arrays: fixed-length sequences of one element type allocated
// in the current region's arena (there is no collector and no reference
// count; storage is reclaimed when its region resets or, for a linear
// array, at its last use). `Array T` holds one machine word per element:
// Int, Nat and Bool values directly, a Float as its IEEE-754 bits (loaded
// into floating-point registers where it is used as a float), and a
// String or data value as its pointer. Each builtin takes the element
// type as an erased implicit argument {T : Type}, so calls are checked at
// T and monomorphization erases it: the code is the same for every T.
//
//	array_new n x      an array of n copies of x; traps unless n ≥ 0 ! {alloc}
//	array_len a        its length
//	array_get a i      element i; traps unless 0 ≤ i < array_len a
//	array_set a i v    a with element i set to v (traps out of bounds);
//	                   in place when a is not used afterwards, else a copy ! {alloc}
//	array_resize a n x a new array of n elements, the first min(n, array_len a)
//	                   those of a and the rest x; consumes a; traps
//	                   unless n ≥ 0 (a growable vector's reallocation) ! {alloc}
//	array_prefetch a i a hint that element i of a is read soon: the
//	                   target's prefetch instruction (x86-64 prefetcht0,
//	                   AArch64 PRFM PLDL1KEEP, RISC-V prefetch.r with
//	                   Zicbop), nothing elsewhere. It never faults and
//	                   never traps, for any i: it changes no value
//	                   (prefetch-place inserts it, implementation.md §13.3)
//
//	numa_bind node n   places the next n arena bytes of the current
//	                   region on NUMA node node (Linux mbind, pages moved
//	                   when already touched); a hint that changes no
//	                   value and does nothing off Linux    ! {alloc}
//	generation_check g e x
//	                   x when the slot generation g equals the
//	                   reference's epoch e; traps (exit 79) otherwise
//	                   (generational-ref, std::genref)
//
//	matrix_new r c     an r×c zero matrix; traps unless r, c ≥ 0     ! {alloc}
//	matrix_rows m      its number of rows
//	matrix_cols m      its number of columns
//	matrix_get m i j   element (i, j); traps unless in bounds
//	matrix_set m i j v a copy with element (i, j) replaced (traps out of bounds) ! {alloc}
//	matrix_add a b     a + b; traps unless the shapes agree         ! {alloc}
//	matrix_sub a b     a − b; traps unless the shapes agree         ! {alloc}
//	matrix_mul a b     the product; traps unless cols a = rows b    ! {alloc}
//	matrix_transpose a the transpose                                ! {alloc}
//	matrix_scale k a   k·a                                          ! {alloc}
//	                   (Int elements, arithmetic modulo 2^64)
//
//	print_int n        writes n and a newline to standard output    ! {io}
//	channel_new n      a session endpoint over a FIFO of n messages ! {alloc}
//	channel_peer c     the other endpoint of c's channel
//
//	string_len s       the number of bytes of s (strings are UTF-8)
//	string_byte s i    byte i of s; traps unless 0 ≤ i < string_len s
//	string_concat a b  a followed by b                              ! {alloc}
//	string_slice s i j bytes i up to j of s; traps unless 0 ≤ i ≤ j ≤ len ! {alloc}
//	string_eq a b      whether a and b hold the same bytes
//	string_of_bytes a i j
//	                   the string of elements i up to j of a (an Array
//	                   Int), each taken modulo 256; traps unless
//	                   0 ≤ i ≤ j ≤ array_len a                 ! {alloc}
//	char_code c        the code point of the Char c (0–0x10FFFF, never a
//	                   surrogate)
//	char_of_code n     the Char with code point n; traps unless n is a
//	                   Unicode scalar value (0 ≤ n ≤ 0x10FFFF, outside
//	                   0xD800–0xDFFF)
//	print_string s     writes s to standard output; returns its length ! {io}
//	                   (files, directories and the rest of the operating
//	                   system are std::io's Io operations)
//
//	shared_new n       n zeroed words shared between threads; only atomic
//	                   operations access them                   ! {alloc}
//	atomic_get s i     word i of s                               ! {shared}
//	atomic_set s i v   stores v at word i of s                   ! {shared}
//	atomic_add s i v   adds v to word i of s; the previous value ! {shared}
//	atomic_cas s i e v stores v at word i if it holds e; the previous value ! {shared}
//	                   (every atomic operation is sequentially consistent;
//	                   all four trap unless 0 ≤ i < n)
//	spawn f x          runs f x on a new thread            ! {par | e}
//	                   (f : Int -> Int ! e, e naming only alloc, ffi,
//	                   par and shared: checkRowBounds)
//	join t             waits for t's thread and returns its result ! {par}
//
//	float_of_int n     n as the nearest binary64 (ties to even)
//	int_of_float x     x truncated toward zero, saturating at the Int range; NaN gives 0
//	float_sqrt x       the correctly rounded square root
//	float_bits x       the IEEE-754 bit pattern of x
//	float_from_bits n  the binary64 with bit pattern n
//
//	sbi_call e f a b c the SBI call of extension e, function f with
//	                   arguments a, b, c (RISC-V ecall: a7 = e, a6 = f,
//	                   a0–a2 = a, b, c); its error code (a0)   ! {sbi}
//	sbi_value e f a b c the same call; its value (a1)          ! {sbi}
//	                   (only in a function with a cap<SBI> parameter:
//	                   no ambient authority, checkCapabilities; only
//	                   riscv64-unknown-none-elf programs have them)
//
//	mmio_read8 c a     the byte at device address a (16, 32, 64:
//	                   wider loads), under a live cap<MMIO(base, len), R>
//	                   whose range covers the access         ! {mmio}
//	mmio_write8 c a v  stores the low byte of v at a (16, 32, 64: wider
//	                   stores), under such a capability granting W
//	mmio_barrier c     orders device accesses (mmio.go)    ! {mmio}
//
//	c_function f       the address of a C function (the platform's C
//	                   ABI) that runs the top-level function f, for C
//	                   code to call back: a callback without an
//	                   environment (ffi.go)
//
//	popcount n         the number of one bits of n (as 64 bits)
//	clz n              the number of leading zero bits of n; 64 for 0
//	ctz n              the number of trailing zero bits of n; 64 for 0
//	mulhi a b          the high 64 bits of the signed 128-bit product a·b
//	umulhi a b         the high 64 bits of the unsigned 128-bit product of
//	                   a and b read as unsigned words (one instruction:
//	                   x86-64 imul/mul, AArch64 smulh/umulh, RISC-V
//	                   mulh/mulhu; four 32-bit products on Wasm and eBPF)
//
// Float is IEEE-754 binary64. Arithmetic and comparisons on Float operands
// elaborate to the primitives named in FloatPrim; Float never mixes with
// Int implicitly.
//
// User declarations shadow these names.

// Builtin names introduced by the mid-end once a bounds proof exists.
const (
	ArrayGetUnchecked = "array_get%unchecked"
	ArraySetUnchecked = "array_set%unchecked"
	ArraySetInPlace   = "array_set%inplace"
	// ArraySetInPlaceUnchecked is an in-place update with a bounds proof.
	ArraySetInPlaceUnchecked = "array_set%inplace%unchecked"
	// ArrayGetLast reads a linear array at its last use and releases it.
	ArrayGetLast = "array_get%last"
	// ArrayGetLastUnchecked reads a linear array at its last use with a
	// bounds proof and releases it.
	ArrayGetLastUnchecked = "array_get%last%unchecked"
	// DivUnchecked and ModUnchecked are truncating signed division and
	// remainder whose divisor is proved nonzero and not −1 against a
	// minimum dividend: they never trap (choices.md C1).
	DivUnchecked = "div%unchecked"
	ModUnchecked = "mod%unchecked"
	// AtomicExclusive marks an atomic section whose arrays are all
	// exclusively owned, so it needs no fences (KAtomic Text).
	AtomicExclusive = "exclusive"
	// CellReuse marks a match whose scrutinee's cell an arm reuses (KMatch
	// Text) and the constructor application built in that cell (KApp
	// Text): the cell of the innermost marked match around it, its old
	// contents read by the arm's pattern (uniqueness.go).
	CellReuse = "reuse%cell"
)

// logicalBuiltin is the builtin an application of name means in the
// logic: the mid-end's array variants (unchecked, in place, releasing)
// compute what the pure builtin does, so the logic reads them as it — a
// definition the mid-end rewrote unfolds to the same atoms, and the proofs
// about it replay — and array_len's atom is len. Other names are
// themselves. A user declaration cannot take a variant's name (they
// contain %).
func logicalBuiltin(name string) string {
	switch name {
	case ArrayGetUnchecked, ArrayGetLast, ArrayGetLastUnchecked:
		return "array_get"
	case ArraySetUnchecked, ArraySetInPlace, ArraySetInPlaceUnchecked:
		return "array_set"
	case "array_len":
		return "len"
	}
	return name
}

// FloatPrim maps an arithmetic or comparison operator on Float operands to
// its primitive: fadd fsub fmul fdiv (Float) and feq fne flt fle fgt fge
// (Bool) with IEEE-754 semantics. They are distinct from the Int operators
// so that integer reasoning (linear arithmetic, the optimizer's algebra)
// never applies to floats. fneg negates.
var FloatPrim = map[string]string{
	"+": "fadd", "-": "fsub", "*": "fmul", "/": "fdiv",
	"=": "feq", "==": "feq", "≡": "feq", "≠": "fne", "!=": "fne",
	"<": "flt", "≤": "fle", "<=": "fle", ">": "fgt", "≥": "fge", ">=": "fge",
}

func builtinPi(params []*Term, result *Term, row Row) *Term {
	t := result
	for i := len(params) - 1; i >= 0; i-- {
		// Arrays and matrices are resources: a builtin takes them at
		// multiplicity 1, so a linear one can be passed (once) and an
		// unrestricted one as often as needed.
		mult := ir.Unrestricted
		if params[i].Kind == KCon && (params[i].Name == "Array" || params[i].Name == "Matrix") {
			mult = ir.Linear
		}
		t = &Term{Kind: KPi, Binds: []*Binding{{Name: "_" + string(rune('a'+i)), Mult: mult, Type: params[i]}},
			Args: []*Term{t}, Type: &Term{Kind: KType}}
		if i == len(params)-1 {
			t.Effect = row // latent at the last argument (latentRow)
		}
	}
	return t
}

// ArrayOf is the type of arrays of elem.
func ArrayOf(elem *Term) *Term { return &Term{Kind: KCon, Name: "Array", Args: []*Term{elem}} }

// ArrayElem is the element type of an array type, nil when t is not one.
func ArrayElem(t *Term) *Term {
	t = typeBase(unwrapComputation(t))
	for t != nil && t.Kind == KRefine && len(t.Args) > 0 {
		t = typeBase(t.Args[0])
	}
	if t == nil || t.Kind != KCon || t.Name != "Array" || len(t.Args) != 1 {
		return nil
	}
	return t.Args[0]
}

// elementPoly abstracts a builtin type over the erased element type T.
func elementPoly(body *Term) *Term {
	return &Term{Kind: KPi, Binds: []*Binding{{Name: "T", Mult: ir.Erased, Implicit: true, Type: &Term{Kind: KType}}},
		Args: []*Term{body}, Type: &Term{Kind: KType}}
}

// builtinStripped reports whether an application of builtin name to n
// arguments no longer carries its erased type arguments (cap-strip
// removed them): it has exactly the builtin's runtime arity.
func builtinStripped(name string, n int) bool {
	ty, ok := builtinType(name)
	if !ok {
		return false
	}
	implicit, total := 0, 0
	for ty != nil && ty.Kind == KPi && len(ty.Binds) > 0 {
		if ty.Binds[0].Implicit {
			implicit++
		}
		total++
		ty = unwrapComputation(ty.Args[0])
	}
	return implicit > 0 && n == total-implicit
}

// ArrayCall splits an application of an array builtin into its name and
// runtime arguments (after the element type, when the application still
// carries it); ok is false for any other term.
func ArrayCall(t *Term) (name string, args []*Term, ok bool) {
	if t == nil || t.Kind != KApp || len(t.Args) == 0 || t.Args[0].Kind != KVar || !isArrayBuiltin(t.Args[0].Name) {
		return "", nil, false
	}
	args = t.Args[1:]
	if !builtinStripped(t.Args[0].Name, len(args)) {
		args = args[1:]
	}
	return t.Args[0].Name, args, true
}

func isArrayBuiltin(name string) bool {
	switch name {
	case "array_new", "array_len", "array_get", ArrayGetUnchecked, ArrayGetLast, ArrayGetLastUnchecked,
		"array_set", ArraySetUnchecked, ArraySetInPlace, ArraySetInPlaceUnchecked, "array_prefetch", "array_resize":
		return true
	}
	return false
}

func builtinType(name string) (*Term, bool) {
	i, str, mat := con("Int"), con("String"), con("Matrix")
	elem := &Term{Kind: KVar, Name: "T"}
	arr := ArrayOf(elem)
	alloc, io := Row{Labels: []string{"alloc"}}, Row{Labels: []string{"io"}}
	shared, par := Row{Labels: []string{"shared"}}, Row{Labels: []string{"par"}}
	switch name {
	case "array_new":
		return elementPoly(builtinPi([]*Term{i, elem}, arr, alloc)), true
	case "array_len":
		return elementPoly(builtinPi([]*Term{arr}, i, Row{})), true
	case "array_get", ArrayGetUnchecked, ArrayGetLast, ArrayGetLastUnchecked:
		return elementPoly(builtinPi([]*Term{arr, i}, elem, Row{})), true
	case "array_set", ArraySetUnchecked, ArraySetInPlace, ArraySetInPlaceUnchecked:
		return elementPoly(builtinPi([]*Term{arr, i, elem}, arr, alloc)), true
	case "array_resize":
		return elementPoly(builtinPi([]*Term{arr, i, elem}, arr, alloc)), true
	case "array_prefetch":
		return elementPoly(builtinPi([]*Term{arr, i}, unitType(), Row{})), true
	case "numa_bind":
		return builtinPi([]*Term{i, i}, unitType(), alloc), true
	case "generation_check":
		return elementPoly(builtinPi([]*Term{i, i, elem}, elem, Row{})), true
	case "matrix_new":
		return builtinPi([]*Term{i, i}, mat, alloc), true
	case "matrix_rows", "matrix_cols":
		return builtinPi([]*Term{mat}, i, Row{}), true
	case "matrix_get":
		return builtinPi([]*Term{mat, i, i}, i, Row{}), true
	case "matrix_set":
		return builtinPi([]*Term{mat, i, i, i}, mat, alloc), true
	case "matrix_add", "matrix_sub", "matrix_mul":
		return builtinPi([]*Term{mat, mat}, mat, alloc), true
	case "matrix_transpose":
		return builtinPi([]*Term{mat}, mat, alloc), true
	case "matrix_scale":
		return builtinPi([]*Term{i, mat}, mat, alloc), true
	case "float_of_int", "float_from_bits":
		return builtinPi([]*Term{i}, con("Float"), Row{}), true
	case "int_of_float", "float_bits":
		return builtinPi([]*Term{con("Float")}, i, Row{}), true
	case "float_sqrt":
		return builtinPi([]*Term{con("Float")}, con("Float"), Row{}), true
	case "popcount", "clz", "ctz":
		return builtinPi([]*Term{i}, i, Row{}), true
	case "mulhi", "umulhi":
		return builtinPi([]*Term{i, i}, i, Row{}), true
	case "sbi_call", "sbi_value":
		return builtinPi([]*Term{i, i, i, i, i}, i, Row{Labels: []string{"sbi"}}), true
	case CFunctionBuiltin:
		// The address of a C function running the top-level function
		// named by the argument (checkForeign, ffi.go).
		return elementPoly(builtinPi([]*Term{elem}, i, Row{})), true
	case "string_len":
		return builtinPi([]*Term{str}, i, Row{}), true
	case "string_byte":
		return builtinPi([]*Term{str, i}, i, Row{}), true
	case "string_concat":
		return builtinPi([]*Term{str, str}, str, alloc), true
	case "string_slice":
		return builtinPi([]*Term{str, i, i}, str, alloc), true
	case "string_eq":
		return builtinPi([]*Term{str, str}, boolType(), Row{}), true
	case "string_of_bytes":
		return builtinPi([]*Term{ArrayOf(i), i, i}, str, alloc), true
	case "char_code":
		return builtinPi([]*Term{con("Char")}, i, Row{}), true
	case "char_of_code":
		return builtinPi([]*Term{i}, con("Char"), Row{}), true
	case "print_string":
		return builtinPi([]*Term{str}, i, io), true
	case "shared_new":
		return builtinPi([]*Term{i}, con("Shared"), alloc), true
	case "atomic_get":
		return builtinPi([]*Term{con("Shared"), i}, i, shared), true
	case "atomic_set":
		return builtinPi([]*Term{con("Shared"), i, i}, unitType(), shared), true
	case "atomic_add":
		return builtinPi([]*Term{con("Shared"), i, i}, i, shared), true
	case "atomic_cas":
		return builtinPi([]*Term{con("Shared"), i, i, i}, i, shared), true
	case "spawn":
		// spawn performs what the thread runs: f's row, bounded to the
		// effects native code performs on any thread (checkRowBounds).
		e := Row{Tail: spawnRowVar}
		fn := builtinPi([]*Term{i}, i, e)
		return builtinPi([]*Term{fn, i}, con("Task"), rowUnion(par, e)), true
	case "join":
		return builtinPi([]*Term{con("Task")}, i, par), true
	case "print_int":
		// Writes the decimal value and a newline to standard output and
		// returns it.
		return builtinPi([]*Term{i}, i, Row{Labels: []string{"io"}}), true
	case "channel_peer":
		// The other endpoint of a channel: the same buffer at the dual
		// protocol; the protocol declaration's duality check relates them.
		s, u := &Term{Kind: KVar, Name: "S"}, &Term{Kind: KVar, Name: "T"}
		pi := builtinPi([]*Term{s}, u, Row{})
		inner := &Term{Kind: KPi, Binds: []*Binding{{Name: "T", Mult: ir.Erased, Implicit: true, Type: &Term{Kind: KType}}},
			Args: []*Term{pi}, Type: &Term{Kind: KType}}
		return &Term{Kind: KPi, Binds: []*Binding{{Name: "S", Mult: ir.Erased, Implicit: true, Type: &Term{Kind: KType}}},
			Args: []*Term{inner}, Type: &Term{Kind: KType}}, true
	case "channel_new":
		// A session endpoint of any protocol S over a buffer of n messages;
		// both parties of a sequential program share it.
		s := &Term{Kind: KVar, Name: "S"}
		pi := builtinPi([]*Term{i}, s, alloc)
		return &Term{Kind: KPi, Binds: []*Binding{{Name: "S", Mult: ir.Erased, Implicit: true, Type: &Term{Kind: KType}}},
			Args: []*Term{pi}, Type: &Term{Kind: KType}}, true
	}
	if a, ok := MMIOBuiltin(name); ok {
		return mmioType(a), true
	}
	return nil, false
}

// IsBuiltin reports whether name is a built-in primitive (arrays,
// output, channels, floats).
func IsBuiltin(name string) bool {
	_, ok := builtinType(name)
	return ok
}

// isBuiltinTypeName reports the type constructors the compiler provides:
// machine types (Int, Bool, Float, …), the built-in containers the backend
// implements natively (Array, Matrix, String, Shared), runtime objects
// (Region, Task, Continuation, Handler, View) and the opaque domain types
// of the research extensions. Qubits and quantum codes are std::quantum
// data; Compressed, Persistent and Bitemporal are std::codec,
// std::persistent and std::bitemporal families, and Lens is the
// std::lens structure. Inductive types (List, Option, Result, Vect,
// Fin, …) are ordinary data declarations.
func isBuiltinTypeName(name string) bool {
	switch name {
	case "Int", "Nat", "Bool", "Unit", "Never", "String", "Char", "Float", "Bytes", "FD",
		"Array", "Matrix", "Shared", "Task", "Region", "Continuation", "Handler", "View",
		"Stream", "Proof", "Measure", "Reliability", "FormalPower", "Shift",
		"cap", "sess", "protocol", "region", "effect", "Σ", "Π":
		return true
	}
	return false
}
