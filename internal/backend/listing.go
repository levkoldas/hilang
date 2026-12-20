package backend

import (
	"encoding/binary"
	"fmt"
	"regexp"
	"strings"

	"golang.org/x/arch/arm64/arm64asm"
	"golang.org/x/arch/riscv64/riscv64asm"
	"golang.org/x/arch/x86/x86asm"
)

// Listing renders encoded machine code as assembly (--emit=asm): Intel
// syntax for x86-64, GNU syntax for AArch64 and RISC-V, the kernel's
// eBPF assembler syntax, and WAT for Wasm. The text is decoded by the
// same independent decoders machine-code validation uses, so it shows
// exactly the bytes that are emitted. Every function gets its label,
// every block start and branch target a local label, and a branch or call
// names its target by label; relocated references name their symbol.
func Listing(target Target, text []byte, funcs []FuncMap, relocs []Reloc) (string, error) {
	switch target {
	case WASM32, WASM64:
		return watListing(text)
	case X86_64, "", AArch64, RISCV64, BPF:
	default:
		return "", fmt.Errorf("backend: no listing for target %q", target)
	}
	if target == "" {
		target = X86_64
	}
	l := &lister{target: target, text: text, labels: map[int]string{}, aliases: map[int][]string{}, relocs: map[int]Reloc{}}
	for _, r := range relocs {
		l.relocs[r.Offset] = r
	}
	for _, fm := range funcs {
		l.labels[fm.Start] = fm.Name
	}
	var sb strings.Builder
	var d machineDecoder
	decoded := make([][]machineInst, len(funcs))
	for i, fm := range funcs {
		insts, err := d.decode(target, text, fm.Start, fm.End)
		if err != nil {
			return "", fmt.Errorf("backend: listing %s: %v", fm.Name, err)
		}
		decoded[i] = append([]machineInst(nil), insts...)
		for b, at := range fm.BlockStarts {
			if at >= fm.End {
				continue
			}
			name := fmt.Sprintf(".L%s.%d", fm.Name, b)
			if _, ok := l.labels[at]; !ok {
				l.labels[at] = name
			} else if at != fm.Start {
				// Empty blocks share their successor's offset.
				l.aliases[at] = append(l.aliases[at], name)
			}
		}
		for _, mi := range decoded[i] {
			if mi.hasTo && !mi.call {
				if _, ok := l.labels[mi.target]; !ok {
					l.labels[mi.target] = fmt.Sprintf(".L%s.%x", fm.Name, mi.target-fm.Start)
				}
			}
		}
	}
	sb.WriteString("\t.text\n")
	for i, fm := range funcs {
		fmt.Fprintf(&sb, "\n\t.globl\t%s\n\t.p2align\t4\n%s:\n", fm.Name, fm.Name)
		insts := decoded[i]
		for k := 0; k < len(insts); k++ {
			mi := &insts[k]
			if mi.at != fm.Start {
				if name, ok := l.labels[mi.at]; ok {
					fmt.Fprintf(&sb, "%s:\n", name)
				}
				for _, name := range l.aliases[mi.at] {
					fmt.Fprintf(&sb, "%s:\n", name)
				}
			}
			var line string
			skip := 0
			switch target {
			case X86_64:
				line = l.x86(mi)
			case AArch64:
				line = l.arm(mi)
			case RISCV64:
				line, skip = l.riscv(insts, k)
			case BPF:
				line = l.bpf(mi)
			}
			fmt.Fprintf(&sb, "\t%s\n", line)
			k += skip
		}
	}
	return sb.String(), nil
}

type lister struct {
	target  Target
	text    []byte
	labels  map[int]string
	aliases map[int][]string // further labels of an offset
	relocs  map[int]Reloc
}

// label names offset at: a function, a block, or an absolute fallback.
func (l *lister) label(at int) string {
	if name, ok := l.labels[at]; ok {
		return name
	}
	return fmt.Sprintf("%#x", at)
}

// relocated returns the symbol of a relocation covering [at, at+size).
func (l *lister) relocated(at, size int) (Reloc, bool) {
	for o := at; o < at+size; o++ {
		if r, ok := l.relocs[o]; ok {
			return r, true
		}
	}
	return Reloc{}, false
}

func symbolPlus(r Reloc) string {
	if r.Addend == 0 {
		return r.Symbol
	}
	return fmt.Sprintf("%s%+d", r.Symbol, r.Addend)
}

var x86RegNames = [...]string{"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"}

func (l *lister) x86(mi *machineInst) string {
	if mi.endbr {
		return "endbr64"
	}
	if b := mi.bmi; b != nil {
		r := func(n int) string { return x86RegNames[n] }
		if b.op == "andn" {
			return fmt.Sprintf("andn %s, %s, %s", r(b.dst), r(b.vvvv), r(b.rm))
		}
		return fmt.Sprintf("%s %s, %s, %s", b.op, r(b.dst), r(b.rm), r(b.vvvv))
	}
	if r, ok := l.relocated(mi.at, mi.size); ok {
		switch mi.x86.Op {
		case x86asm.CALL, x86asm.JMP:
			return fmt.Sprintf("%s %s", strings.ToLower(mi.x86.Op.String()), symbolPlus(r))
		case x86asm.LEA:
			dst := strings.ToLower(mi.x86.Args[0].String())
			return fmt.Sprintf("lea %s, [rip+%s]", dst, symbolPlus(r))
		}
	}
	// IntelSyntax adds the instruction length to pc and treats pc 0 as
	// unknown, so offsets are biased by listBias.
	const listBias = 1 << 32
	return x86asm.IntelSyntax(mi.x86, uint64(mi.at)+listBias, func(addr uint64) (string, uint64) {
		if name, ok := l.labels[int(addr-listBias)]; ok {
			return name, addr
		}
		return "", 0
	})
}

var pcRelOperand = regexp.MustCompile(`\.\+0x[0-9a-f]+`)

func (l *lister) arm(mi *machineInst) string {
	var word [4]byte
	binary.LittleEndian.PutUint32(word[:], mi.arm.Enc)
	inst, err := arm64asm.Decode(word[:])
	var text string
	if err != nil {
		// An instruction arm64asm lacks (armUndecoded).
		text = armUndecodedText(mi.arm.Enc)
	} else {
		text = arm64asm.GNUSyntax(inst)
	}
	if r, ok := l.relocs[mi.at]; ok {
		switch r.Kind {
		case RelocA64Call26:
			return "bl " + symbolPlus(r)
		case RelocA64AdrPage:
			return fmt.Sprintf("adrp x%d, %s", mi.arm.Enc&31, symbolPlus(r))
		case RelocA64AddLo12:
			return fmt.Sprintf("add x%d, x%d, :lo12:%s", mi.arm.Enc&31, mi.arm.Enc>>5&31, symbolPlus(r))
		}
	}
	if mi.hasTo || inst.Op == arm64asm.ADR {
		target := mi.target
		if !mi.hasTo {
			target = mi.at + armADROffset(mi.arm.Enc)
		}
		text = pcRelOperand.ReplaceAllLiteralString(text, l.label(target))
	}
	return text
}

// armADROffset is adr's byte offset.
func armADROffset(w uint32) int {
	imm := int32(w>>5&0x7ffff)<<2 | int32(w>>29&3)
	return int(imm << 11 >> 11)
}

// armUndecodedText formats the instructions armUndecoded accepts.
func armUndecodedText(w uint32) string {
	rd, rn, rs := w&31, w>>5&31, w>>16&31
	switch {
	case w&0xfffffc00 == 0xdac01800:
		return fmt.Sprintf("ctz x%d, x%d", rd, rn)
	case w&0xfffffc00 == 0xdac01c00:
		return fmt.Sprintf("cnt x%d, x%d", rd, rn)
	case w&0xffe0fc00 == 0xc8e0fc00:
		return fmt.Sprintf("casal x%d, x%d, [x%d]", rs, rd, rn)
	case w&0xffe0fc00 == 0xf8e00000:
		return fmt.Sprintf("ldaddal x%d, x%d, [x%d]", rs, rd, rn)
	}
	return fmt.Sprintf(".inst %#08x", w)
}

var riscvABINames = [...]string{"zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1",
	"a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9",
	"s10", "s11", "t3", "t4", "t5", "t6"}

var riscvXReg = regexp.MustCompile(`\bx([0-9]+)\b`)
var riscvFReg = regexp.MustCompile(`\bf([0-9]+)\b`)

var riscvFABINames = [...]string{"ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1",
	"fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7",
	"fs8", "fs9", "fs10", "fs11", "ft8", "ft9", "ft10", "ft11"}

// riscvABI renames x<n>/f<n> to their ABI names, as GNU objdump prints.
func riscvABI(s string) string {
	s = riscvXReg.ReplaceAllStringFunc(s, func(m string) string {
		var n int
		fmt.Sscanf(m[1:], "%d", &n)
		return riscvABINames[n&31]
	})
	return riscvFReg.ReplaceAllStringFunc(s, func(m string) string {
		var n int
		fmt.Sscanf(m[1:], "%d", &n)
		return riscvFABINames[n&31]
	})
}

// riscv formats insts[k]; an auipc ra + jalr ra call pair becomes the
// call pseudo-instruction, an auipc t1 + jalr zero tail-jump pair the
// tail pseudo-instruction (skip 1).
func (l *lister) riscv(insts []machineInst, k int) (string, int) {
	mi := &insts[k]
	if r, ok := l.relocs[mi.at]; ok {
		rd := riscvABINames[mi.rv.Enc>>7&31]
		switch r.Kind {
		case RelocRVCallPLT:
			if mi.rv.Enc>>7&31 == riscvT1 {
				return "tail " + symbolPlus(r), 1
			}
			return "call " + symbolPlus(r), 1
		case RelocRVPCRelHi20:
			return fmt.Sprintf("auipc %s, %%pcrel_hi(%s)", rd, symbolPlus(r)), 0
		case RelocRVPCRelLo12I:
			return fmt.Sprintf("addi %s, %s, %%pcrel_lo(%s)", rd, riscvABINames[mi.rv.Enc>>15&31], r.Symbol), 0
		}
	}
	if mi.call && mi.rv.Op == riscv64asm.AUIPC {
		return "call " + l.label(mi.target), 1
	}
	if mi.jump && mi.rv.Op == riscv64asm.AUIPC {
		return "tail " + l.label(mi.target), 1
	}
	var word [4]byte
	binary.LittleEndian.PutUint32(word[:], mi.rv.Enc)
	inst, err := riscv64asm.Decode(word[:])
	if err != nil {
		return fmt.Sprintf(".word %#08x", mi.rv.Enc), 0
	}
	text := riscvABI(riscv64asm.GNUSyntax(inst))
	if mi.hasTo {
		// The offset is the last operand.
		if i := strings.LastIndexAny(text, ", "); i >= 0 {
			text = text[:i+1] + l.label(mi.target)
		}
	}
	return text, 0
}

// bpfSizeNames are the C types of the eBPF access sizes.
var bpfSizeNames = map[byte]string{0x00: "u32", 0x08: "u16", 0x10: "u8", 0x18: "u64"}

// bpfHelperNames name the kernel helpers the encoder calls.
var bpfHelperNames = map[int32]string{
	bpfHelperMapLookup: "bpf_map_lookup_elem", bpfHelperMapUpdate: "bpf_map_update_elem",
	bpfHelperMapDelete: "bpf_map_delete_elem", bpfHelperKtimeGetNs: "bpf_ktime_get_ns",
	bpfHelperTracePrintk: "bpf_trace_printk", bpfHelperPrandomU32: "bpf_get_prandom_u32",
	bpfHelperSmpProcessor: "bpf_get_smp_processor_id", bpfHelperPidTgid: "bpf_get_current_pid_tgid",
	bpfHelperRedirect: "bpf_redirect", bpfHelperSkbLoadBytes: "bpf_skb_load_bytes",
	bpfHelperRingbufOutput: "bpf_ringbuf_output",
}

func (l *lister) bpf(mi *machineInst) string {
	b := l.text[mi.at : mi.at+mi.size]
	op := b[0]
	dst, src := b[1]&15, b[1]>>4
	off := int16(binary.LittleEndian.Uint16(b[2:]))
	imm := int32(binary.LittleEndian.Uint32(b[4:]))
	operand := func() string {
		if op&bpfX != 0 {
			return fmt.Sprintf("r%d", src)
		}
		return fmt.Sprintf("%d", imm)
	}
	switch {
	case op == bpfLDDW && src == bpfPseudoMapFD:
		return fmt.Sprintf("r%d = map ll", dst) // R_BPF_64_64 names the map
	case op == bpfLDDW:
		v := uint64(uint32(imm)) | uint64(binary.LittleEndian.Uint32(b[12:]))<<32
		return fmt.Sprintf("r%d = %#x ll", dst, v)
	case op == bpfEXIT:
		return "exit"
	case op == bpfCALL && src == bpfPseudoCall:
		return "call " + l.label(mi.target)
	case op == bpfCALL:
		if name, ok := bpfHelperNames[imm]; ok {
			return "call " + name
		}
		return fmt.Sprintf("call %d", imm)
	case op == bpfJA:
		return "goto " + l.label(mi.target)
	case op == bpfToBE:
		return fmt.Sprintf("r%d = be%d r%d", dst, imm, dst)
	case op == bpfAtomicAddDW:
		return fmt.Sprintf("lock *(u64 *)(r%d %+d) += r%d", dst, off, src)
	case op&7 == 0x01 && op&0xe0 == 0x60: // LDX
		return fmt.Sprintf("r%d = *(%s *)(r%d %+d)", dst, bpfSizeNames[op&0x18], src, off)
	case op&7 == 0x03 && op&0xe0 == 0x60: // STX
		return fmt.Sprintf("*(%s *)(r%d %+d) = r%d", bpfSizeNames[op&0x18], dst, off, src)
	case op&7 == 0x02 && op&0xe0 == 0x60: // ST
		return fmt.Sprintf("*(%s *)(r%d %+d) = %d", bpfSizeNames[op&0x18], dst, off, imm)
	case op&7 == 0x05:
		cmp := map[byte]string{0x10: "==", 0x50: "!=", 0x60: "s>", 0x70: "s>=", 0xc0: "s<", 0xd0: "s<=", 0x20: ">", 0x30: ">=", 0xa0: "<", 0xb0: "<="}[op&0xf0]
		return fmt.Sprintf("if r%d %s %s goto %s", dst, cmp, operand(), l.label(mi.target))
	case op&7 == 0x07:
		alu := map[byte]string{0x00: "+=", 0x10: "-=", 0x20: "*=", 0x30: "/=", 0x40: "|=", 0x50: "&=", 0x60: "<<=", 0x70: ">>=", 0x90: "%=", 0xa0: "^=", 0xb0: "=", 0xc0: "s>>="}[op&0xf0]
		if op&0xf0 == 0x80 {
			return fmt.Sprintf("r%d = -r%d", dst, dst)
		}
		if off == 1 && (op&0xf0 == 0x30 || op&0xf0 == 0x90) {
			alu = "s" + alu // ISA v4 signed division and modulo
		}
		return fmt.Sprintf("r%d %s %s", dst, alu, operand())
	}
	return fmt.Sprintf(".quad %#016x", binary.LittleEndian.Uint64(b))
}

// --- WAT ---

// watListing disassembles a Wasm module into the WebAssembly text format.
func watListing(mod []byte) (string, error) {
	if len(mod) < 8 || string(mod[:4]) != "\x00asm" {
		return "", fmt.Errorf("backend: listing: not a Wasm module")
	}
	r := &wasmReader{b: mod, at: 8}
	var types []string
	var imports []string
	importedFuncs := 0
	var funcTypes []uint64
	names := map[uint64]string{}
	var memory, globals []string
	var exports []watExport
	var bodies [][]byte
	for r.at < len(r.b) {
		id := r.byte()
		size := int(r.uleb())
		end := r.at + size
		sec := &wasmReader{b: r.b[:end], at: r.at}
		switch id {
		case 0:
			name := sec.name()
			if name == "name" {
				for sec.at < end {
					sub := sec.byte()
					subEnd := sec.at + int(sec.uleb())
					if sub == 1 {
						for n := sec.uleb(); n > 0; n-- {
							idx := sec.uleb()
							names[idx] = sec.name()
						}
					}
					sec.at = subEnd
				}
			}
		case 1:
			for n, i := sec.uleb(), uint64(0); i < n; i++ {
				sec.byte() // 0x60
				params := sec.valTypes()
				results := sec.valTypes()
				t := "(func"
				if len(params) > 0 {
					t += " (param " + strings.Join(params, " ") + ")"
				}
				if len(results) > 0 {
					t += " (result " + strings.Join(results, " ") + ")"
				}
				types = append(types, t+")")
			}
		case 2:
			for n := sec.uleb(); n > 0; n-- {
				module, field := sec.name(), sec.name()
				kind := sec.byte()
				switch kind {
				case 0:
					imports = append(imports, fmt.Sprintf("(import %q %q (func $%s (type %d)))", module, field, field, sec.uleb()))
					names[uint64(importedFuncs)] = field
					importedFuncs++
				default:
					return "", fmt.Errorf("backend: listing: import kind %d", kind)
				}
			}
		case 3:
			for n := sec.uleb(); n > 0; n-- {
				funcTypes = append(funcTypes, sec.uleb())
			}
		case 5:
			for n := sec.uleb(); n > 0; n-- {
				flags := sec.byte()
				min := sec.uleb()
				idx := ""
				if flags&4 != 0 {
					idx = "i64 "
				}
				if flags&1 != 0 {
					memory = append(memory, fmt.Sprintf("(memory %s%d %d)", idx, min, sec.uleb()))
				} else {
					memory = append(memory, fmt.Sprintf("(memory %s%d)", idx, min))
				}
			}
		case 6:
			for n, i := sec.uleb(), 0; i < int(n); i++ {
				t := wasmValType(sec.byte())
				mut := sec.byte()
				init := watConstExpr(sec)
				if mut == 1 {
					t = "(mut " + t + ")"
				}
				globals = append(globals, fmt.Sprintf("(global (;%d;) %s (%s))", i, t, init))
			}
		case 7:
			for n := sec.uleb(); n > 0; n-- {
				name := sec.name()
				kind := sec.byte()
				idx := sec.uleb()
				exports = append(exports, watExport{name, kind, idx})
			}
		case 10:
			for n := sec.uleb(); n > 0; n-- {
				size := int(sec.uleb())
				bodies = append(bodies, sec.b[sec.at:sec.at+size])
				sec.at += size
			}
		}
		r.at = end
	}
	if r.err != nil {
		return "", r.err
	}
	var sb strings.Builder
	sb.WriteString("(module\n")
	for i, t := range types {
		fmt.Fprintf(&sb, "  (type (;%d;) %s)\n", i, t)
	}
	for _, imp := range imports {
		fmt.Fprintf(&sb, "  %s\n", imp)
	}
	for i, body := range bodies {
		idx := uint64(importedFuncs + i)
		name := names[idx]
		if name == "" {
			name = fmt.Sprintf("f%d", idx)
		}
		text, err := watFunction(name, funcTypes[i], body, names)
		if err != nil {
			return "", fmt.Errorf("backend: listing %s: %w", name, err)
		}
		sb.WriteString(text)
	}
	for _, m := range memory {
		fmt.Fprintf(&sb, "  %s\n", m)
	}
	for _, g := range globals {
		fmt.Fprintf(&sb, "  %s\n", g)
	}
	for _, e := range exports {
		what := map[byte]string{0: "func", 1: "table", 2: "memory", 3: "global"}[e.kind]
		ref := fmt.Sprint(e.index)
		if e.kind == 0 {
			ref = "$" + names[e.index] // the name section follows the exports
		}
		fmt.Fprintf(&sb, "  (export %q (%s %s))\n", e.name, what, ref)
	}
	sb.WriteString(")\n")
	return sb.String(), nil
}

type watExport struct {
	name  string
	kind  byte
	index uint64
}

type wasmReader struct {
	b   []byte
	at  int
	err error
}

func (r *wasmReader) byte() byte {
	if r.at >= len(r.b) {
		if r.err == nil {
			r.err = fmt.Errorf("backend: listing: truncated Wasm at %d", r.at)
		}
		return 0
	}
	c := r.b[r.at]
	r.at++
	return c
}

func (r *wasmReader) uleb() uint64 {
	var v uint64
	for shift := 0; ; shift += 7 {
		c := r.byte()
		v |= uint64(c&0x7f) << shift
		if c&0x80 == 0 || r.err != nil {
			return v
		}
	}
}

func (r *wasmReader) sleb() int64 {
	var v int64
	shift := 0
	for {
		c := r.byte()
		v |= int64(c&0x7f) << shift
		shift += 7
		if c&0x80 == 0 || r.err != nil {
			if shift < 64 && c&0x40 != 0 {
				v |= -1 << shift
			}
			return v
		}
	}
}

func (r *wasmReader) name() string {
	n := int(r.uleb())
	if r.at+n > len(r.b) {
		r.err = fmt.Errorf("backend: listing: truncated name")
		return ""
	}
	s := string(r.b[r.at : r.at+n])
	r.at += n
	return s
}

func (r *wasmReader) valTypes() []string {
	n := r.uleb()
	out := make([]string, 0, n)
	for ; n > 0; n-- {
		out = append(out, wasmValType(r.byte()))
	}
	return out
}

func wasmValType(t byte) string {
	switch t {
	case 0x7f:
		return "i32"
	case 0x7e:
		return "i64"
	case 0x7d:
		return "f32"
	case 0x7c:
		return "f64"
	case 0x7b:
		return "v128"
	}
	return fmt.Sprintf("type%#x", t)
}

func watConstExpr(r *wasmReader) string {
	var parts []string
	for r.err == nil {
		op := r.byte()
		switch op {
		case 0x0b:
			return strings.Join(parts, " ")
		case 0x41:
			parts = append(parts, fmt.Sprintf("i32.const %d", int32(r.sleb())))
		case 0x42:
			parts = append(parts, fmt.Sprintf("i64.const %d", r.sleb()))
		default:
			r.err = fmt.Errorf("backend: listing: constant expression opcode %#x", op)
		}
	}
	return ""
}

// wasmOps names the opcodes without immediates (MVP numeric and
// conversion instructions).
var wasmOps = map[byte]string{0x00: "unreachable", 0x01: "nop", 0x0f: "return", 0x1a: "drop", 0x1b: "select",
	0x45: "i32.eqz", 0x46: "i32.eq", 0x47: "i32.ne", 0x48: "i32.lt_s", 0x49: "i32.lt_u", 0x4a: "i32.gt_s",
	0x4b: "i32.gt_u", 0x4c: "i32.le_s", 0x4d: "i32.le_u", 0x4e: "i32.ge_s", 0x4f: "i32.ge_u",
	0x50: "i64.eqz", 0x51: "i64.eq", 0x52: "i64.ne", 0x53: "i64.lt_s", 0x54: "i64.lt_u", 0x55: "i64.gt_s",
	0x56: "i64.gt_u", 0x57: "i64.le_s", 0x58: "i64.le_u", 0x59: "i64.ge_s", 0x5a: "i64.ge_u",
	0x61: "f64.eq", 0x62: "f64.ne", 0x63: "f64.lt", 0x64: "f64.gt", 0x65: "f64.le", 0x66: "f64.ge",
	0x67: "i32.clz", 0x68: "i32.ctz", 0x69: "i32.popcnt", 0x6a: "i32.add", 0x6b: "i32.sub", 0x6c: "i32.mul",
	0x6d: "i32.div_s", 0x6e: "i32.div_u", 0x6f: "i32.rem_s", 0x70: "i32.rem_u", 0x71: "i32.and", 0x72: "i32.or",
	0x73: "i32.xor", 0x74: "i32.shl", 0x75: "i32.shr_s", 0x76: "i32.shr_u", 0x77: "i32.rotl", 0x78: "i32.rotr",
	0x79: "i64.clz", 0x7a: "i64.ctz", 0x7b: "i64.popcnt", 0x7c: "i64.add", 0x7d: "i64.sub", 0x7e: "i64.mul",
	0x7f: "i64.div_s", 0x80: "i64.div_u", 0x81: "i64.rem_s", 0x82: "i64.rem_u", 0x83: "i64.and", 0x84: "i64.or",
	0x85: "i64.xor", 0x86: "i64.shl", 0x87: "i64.shr_s", 0x88: "i64.shr_u", 0x89: "i64.rotl", 0x8a: "i64.rotr",
	0x99: "f64.abs", 0x9a: "f64.neg", 0x9f: "f64.sqrt", 0xa0: "f64.add", 0xa1: "f64.sub", 0xa2: "f64.mul",
	0xa3: "f64.div", 0xa7: "i32.wrap_i64", 0xaa: "i32.trunc_f64_s", 0xac: "i64.extend_i32_s",
	0xad: "i64.extend_i32_u", 0xb0: "i64.trunc_f64_s", 0xb9: "f64.convert_i64_s",
	0xbd: "i64.reinterpret_f64", 0xbf: "f64.reinterpret_i64", 0xc4: "i64.extend32_s"}

// wasmMemOps names the load/store opcodes (memarg immediates).
var wasmMemOps = map[byte]string{0x28: "i32.load", 0x29: "i64.load", 0x2b: "f64.load", 0x2d: "i32.load8_u",
	0x31: "i64.load8_u", 0x35: "i64.load32_u", 0x36: "i32.store", 0x37: "i64.store", 0x39: "f64.store",
	0x3a: "i32.store8", 0x3c: "i64.store8", 0x3e: "i64.store32"}

// wasmPrefixed names the 0xfc (saturating truncation, bulk memory), 0xfd
// (SIMD) and 0xfe (threads) instructions the encoder emits.
var wasmPrefixed = map[byte]map[uint64]string{
	0xfc: {6: "i64.trunc_sat_f64_s", 7: "i64.trunc_sat_f64_u"},
	0xfd: {0: "v128.load", 11: "v128.store", 18: "i64x2.splat", 29: "i64x2.extract_lane", 77: "v128.and", 80: "v128.or",
		81: "v128.xor", 203: "i64x2.shl", 204: "i64x2.shr_s", 206: "i64x2.add", 209: "i64x2.sub", 213: "i64x2.mul"},
	0xfe: {3: "atomic.fence", 0x11: "i64.atomic.load", 0x18: "i64.atomic.store", 0x1f: "i64.atomic.rmw.add", 0x4e: "i64.atomic.rmw.cmpxchg"},
}

func watFunction(name string, typ uint64, body []byte, names map[uint64]string) (string, error) {
	r := &wasmReader{b: body}
	var sb strings.Builder
	fmt.Fprintf(&sb, "  (func $%s (type %d)", name, typ)
	for n := r.uleb(); n > 0; n-- {
		count := r.uleb()
		t := wasmValType(r.byte())
		for range count {
			sb.WriteString(" (local " + t + ")")
		}
	}
	sb.WriteString("\n")
	depth := 2
	line := func(format string, args ...any) {
		sb.WriteString(strings.Repeat("  ", depth))
		fmt.Fprintf(&sb, format, args...)
		sb.WriteByte('\n')
	}
	blockType := func() string {
		t := r.byte()
		if t == 0x40 {
			return ""
		}
		return " (result " + wasmValType(t) + ")"
	}
	memarg := func() string {
		align := r.uleb()
		s := ""
		if align&0x40 != 0 { // multi-memory: a memory index follows
			s = fmt.Sprintf(" %d", r.uleb())
			align &^= 0x40
		}
		off := r.uleb()
		if off != 0 {
			s += fmt.Sprintf(" offset=%d", off)
		}
		return s + fmt.Sprintf(" align=%d", uint64(1)<<align)
	}
	for r.at < len(r.b) && r.err == nil {
		op := r.byte()
		switch op {
		case 0x02, 0x03, 0x04:
			line("%s%s", map[byte]string{0x02: "block", 0x03: "loop", 0x04: "if"}[op], blockType())
			depth++
		case 0x05:
			depth--
			line("else")
			depth++
		case 0x0b:
			depth--
			if depth >= 2 {
				line("end")
			}
		case 0x0c, 0x0d:
			line("%s %d", map[byte]string{0x0c: "br", 0x0d: "br_if"}[op], r.uleb())
		case 0x10, 0x12:
			idx := r.uleb()
			line("%s $%s", map[byte]string{0x10: "call", 0x12: "return_call"}[op], names[idx])
		case 0x11, 0x13:
			typ, table := r.uleb(), r.uleb()
			line("%s %d (type %d)", map[byte]string{0x11: "call_indirect", 0x13: "return_call_indirect"}[op], table, typ)
		case 0x20, 0x21, 0x22:
			line("%s %d", map[byte]string{0x20: "local.get", 0x21: "local.set", 0x22: "local.tee"}[op], r.uleb())
		case 0x23, 0x24:
			line("%s %d", map[byte]string{0x23: "global.get", 0x24: "global.set"}[op], r.uleb())
		case 0x3f, 0x40:
			mem := r.uleb()
			name := map[byte]string{0x3f: "memory.size", 0x40: "memory.grow"}[op]
			if mem != 0 {
				line("%s %d", name, mem)
			} else {
				line("%s", name)
			}
		case 0x41:
			line("i32.const %d", int32(r.sleb()))
		case 0x42:
			line("i64.const %d", r.sleb())
		case 0x44:
			if r.at+8 > len(r.b) {
				return "", fmt.Errorf("truncated f64.const")
			}
			line("f64.const %#x (;bits;)", binary.LittleEndian.Uint64(r.b[r.at:]))
			r.at += 8
		case 0xfc, 0xfd, 0xfe:
			sub := r.uleb()
			n, ok := wasmPrefixed[op][sub]
			if !ok {
				return "", fmt.Errorf("unknown opcode %#x %d", op, sub)
			}
			switch {
			case op == 0xfe && sub == 3:
				r.byte()
				line("%s", n)
			case op == 0xfe, op == 0xfd && (sub == 0 || sub == 11):
				line("%s%s", n, memarg())
			case op == 0xfd && sub == 29:
				line("%s %d", n, r.byte())
			default:
				line("%s", n)
			}
		default:
			if n, ok := wasmMemOps[op]; ok {
				line("%s%s", n, memarg())
				continue
			}
			n, ok := wasmOps[op]
			if !ok {
				return "", fmt.Errorf("unknown opcode %#x at %d", op, r.at-1)
			}
			line("%s", n)
		}
	}
	if r.err != nil {
		return "", r.err
	}
	sb.WriteString("  )\n")
	return sb.String(), nil
}
