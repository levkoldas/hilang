package backend

// What code generators outside the package (codegen's LLVM IR emitter)
// need to translate a module's MIR exactly as the encoders do.

// SysArg is one register argument of a Linux system call: Inst.Args[Operand],
// or the constant Value when Operand is negative.
type SysArg struct {
	Operand int
	Value   uint64
}

// LinuxSyscall is the Linux system call an OpSys of kind makes on target:
// its number and its register arguments.
func LinuxSyscall(kind string, target Target) (uint64, []SysArg, error) {
	call, err := linuxSyscall(kind, target)
	if err != nil {
		return 0, nil, err
	}
	args := make([]SysArg, len(call.args))
	for i, a := range call.args {
		args[i] = SysArg{Operand: a.operand, Value: a.value}
	}
	return call.number, args, nil
}

// Constants is m's constant pool and the items OpDataAddr names in it.
func (m *Module) Constants() ([]byte, []DataSym) {
	if m.rodata == nil {
		return nil, nil
	}
	return m.rodata.bytes, m.rodata.syms
}

// StaticData is the size of m's zero-initialized writable data and the
// items OpDataAddr names in it, at offsets from its start.
func (m *Module) StaticData() (int, []DataSym) {
	if m.rodata == nil {
		return 0, nil
	}
	return m.rodata.bssSize, m.rodata.bss
}

// Atomic operation names (OpAtomic's Target).
const (
	AtomicGet = atomicGet
	AtomicSet = atomicSet
	AtomicAdd = atomicAdd
	AtomicCAS = atomicCAS
)

// Exit statuses of the traps (choices.md C2) native code exits with.
const (
	TrapBounds   = trapExitCode
	TrapArena    = allocTrapCode
	TrapOverflow = overflowExitCode
	TrapStack    = stackOverflowExitCode
	TrapDivision = divZeroExitCode
)

// Arena reservation of hosted programs (mapArena): MAP_NORESERVE from
// ArenaReserve bytes, halving down to ArenaMinimum.
const (
	ArenaReserve = arenaReserve
	ArenaMinimum = arenaMinimum
)
