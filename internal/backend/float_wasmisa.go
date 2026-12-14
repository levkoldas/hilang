package backend

// WebAssembly binary64 operations: values live in i64 locals as bit
// patterns and are reinterpreted around each f64 instruction.

const (
	wasmF64ReinterpretI64 = 0xbf
	wasmI64ReinterpretF64 = 0xbd
	wasmI64ExtendI32U     = 0xad
)

// pushF64 leaves the operand v on the stack as an f64.
func (e *wasmEncoder) pushF64(v Value) error {
	if err := e.push(v); err != nil {
		return err
	}
	e.emit(wasmF64ReinterpretI64)
	return nil
}

func (e *wasmEncoder) float(inst Inst) error {
	switch inst.Op {
	case OpFAdd, OpFSub, OpFMul, OpFDiv, OpFEq, OpFNe, OpFLt, OpFLe:
		op := map[Opcode]byte{
			OpFAdd: 0xa0, OpFSub: 0xa1, OpFMul: 0xa2, OpFDiv: 0xa3,
			OpFEq: 0x61, OpFNe: 0x62, OpFLt: 0x63, OpFLe: 0x65,
		}[inst.Op]
		if err := e.pushF64(inst.A); err != nil {
			return err
		}
		if err := e.pushF64(inst.B); err != nil {
			return err
		}
		e.emit(op)
		if inst.Op >= OpFEq {
			e.emit(wasmI64ExtendI32U)
		} else {
			e.emit(wasmI64ReinterpretF64)
		}
	case OpFSqrt:
		if err := e.pushF64(inst.A); err != nil {
			return err
		}
		e.emit(0x9f, wasmI64ReinterpretF64) // f64.sqrt
	case OpIntToFloat:
		if err := e.push(inst.A); err != nil {
			return err
		}
		e.emit(0xb9, wasmI64ReinterpretF64) // f64.convert_i64_s
	case OpFloatToInt:
		if err := e.pushF64(inst.A); err != nil {
			return err
		}
		e.emit(0xfc, 0x06) // i64.trunc_sat_f64_s: saturating, NaN → 0
	}
	return e.localSet(inst.Dst)
}
