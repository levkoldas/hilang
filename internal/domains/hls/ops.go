package hls

import "strings"

// The operations of a datapath. Each runs on a unit class: the arithmetic
// and logic operations on their own class, the signed comparisons (Bool
// results, 0 or 1) on comparators and the conditional on multiplexers.
// Values are 64-bit words; arithmetic wraps, which agrees with HILANG's
// checked arithmetic whenever the function does not trap.
var unitOf = map[string]string{
	"add": "add", "sub": "sub", "mul": "mul", "and": "and", "or": "or", "xor": "xor",
	"lt": "compare", "le": "compare", "gt": "compare", "ge": "compare", "eq": "compare", "ne": "compare",
	"mux": "select",
}

// arity is the number of operands of each operation.
func arity(op string) int {
	if op == "mux" {
		return 3
	}
	return 2
}

// unit is the class of the units that run n.
func (n Node) unit() string { return unitOf[n.Op] }

func bit(c bool) uint64 {
	if c {
		return 1
	}
	return 0
}

// evalOp evaluates op on its operands: a left fold for the arithmetic and
// logic operations, signed comparison, and the conditional choosing its
// second operand when the first is not zero.
func evalOp(op string, a []uint64) uint64 {
	switch op {
	case "lt":
		return bit(int64(a[0]) < int64(a[1]))
	case "le":
		return bit(int64(a[0]) <= int64(a[1]))
	case "gt":
		return bit(int64(a[0]) > int64(a[1]))
	case "ge":
		return bit(int64(a[0]) >= int64(a[1]))
	case "eq":
		return bit(a[0] == a[1])
	case "ne":
		return bit(a[0] != a[1])
	case "mux":
		if a[0] != 0 {
			return a[1]
		}
		return a[2]
	}
	acc := a[0]
	for _, v := range a[1:] {
		switch op {
		case "sub":
			acc -= v
		case "mul":
			acc *= v
		case "and":
			acc &= v
		case "or":
			acc |= v
		case "xor":
			acc ^= v
		default:
			acc += v
		}
	}
	return acc
}

var verilogBinary = map[string]string{"add": " + ", "sub": " - ", "mul": " * ", "and": " & ", "or": " | ", "xor": " ^ ",
	"lt": " < ", "le": " <= ", "gt": " > ", "ge": " >= ", "eq": " == ", "ne": " != "}

// verilogExpr renders op on its operands: comparisons of Int operands are
// signed, and their one-bit result is zero-extended into the register.
func verilogExpr(op string, args []string) string {
	switch op {
	case "mux":
		return args[0] + " ? " + args[1] + " : " + args[2]
	case "lt", "le", "gt", "ge":
		return "$signed(" + args[0] + ")" + verilogBinary[op] + "$signed(" + args[1] + ")"
	}
	return strings.Join(args, verilogBinary[op])
}
