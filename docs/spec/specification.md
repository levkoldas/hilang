# HILANG Implementable Specification (v1.0)

> **Purpose.** This is the normative specification for HILANG. It converts the design manifesto and pass catalog in `docs/spec/implementation.md` into a precise construction contract.
>
> **Overarching goals.** (1) Maximum performance in all domains. (2) Correctness by construction.  
> **Hard constraint.** Emitted programs have **no garbage collector and no reference counting** (axiom A13). Reclamation is deterministic: linear drop and explicit region reset.
> **Compatibility policy.** No backwards compatibility, no legacy support, no shims, no deprecation paths, and no dual code paths. Breaking changes are always preferred.

---

## 0. How to read this document

### 0.1 Normative language

- **MUST** — required for conformance.
- **SHOULD** — required unless a recorded implementation choice justifies deviation.
- **MAY** — a permitted implementation choice.
- **Implementation-defined** — the choice MUST be recorded in `docs/spec/choices.md` and preserve all stated invariants.

### 0.2 Questions this document answers

| Prior gap | Resolution |
|---|---|
| No concrete grammar | §1 gives full lexical spec and EBNF |
| No elaboration algorithm | §2.3 gives bidirectional rules, unification, constraint solving |
| No dynamic semantics | §2.4 gives an abstract machine |
| No IR schemas | §4.2 gives Rust type definitions for every IR layer |
| No pass contracts | §4.3 defines the pass registry and group contracts |
| No ABI | §5.1–5.3 freeze calling conventions, frame layout, handler ABI |
| No ELF byte layout | §5.4 specifies headers, sections, segments, relocations |
| No verification format | §8 gives certificate CBOR schema and kernel algorithm |
| No build order | §10 gives phases with executable acceptance tests |
| No library API decisions | §9.2 pins Cargo workspace crates and exact usage |

### 0.3 Bootstrap rule

The agent MUST first implement `HI0` (§10.1), a minimal subset that compiles and runs a program on x86-64 Linux. No later feature may be started before the current phase's acceptance tests pass.

### 0.4 Completeness rule

Every pass named in `docs/spec/implementation.md` §§4.3–52.2 MUST eventually be implemented. This document defines the uniform interfaces; the per-pass transformation text in `docs/spec/implementation.md` is normative for behavior.

### 0.5 Design axioms (normative)

| # | Axiom | Requirement in this specification |
|---|---|---|
| A1 | Agent-first explicitness | §1 verbose syntax, structured diagnostics (§7.1), all inferred facts writable |
| A2 | Total by default | `div` effect declared; termination metric in signature (§1.2, §2.3) |
| A3 | No undefined behavior | static exclusion or defined trap (§6, `hi_trap`); §8 verification |
| A4 | Proof irrelevance and erasure | multiplicity `0`, no runtime representation, proof as optimizer fact (§2.1, §3.2) |
| A5 | Quantitative type theory | multiplicities `0/1/ω` on every binder (§1.3, §2.3) |
| A6 | Algebraic effects with rows | declared, row-polymorphic, user handlers (§1.3, §2.7) |
| A7 | Refinements plus kernel proofs | SMT + dual solvers + kernel recheck (§2.5, §8.2) |
| A8 | Grades first-class | ordered semirings available to pass manager (§2.6, §4.5) |
| A9 | Contracts reach the backend | no silent annotation drop (§4.3, §4.4) |
| A10 | Effects are the mod/ref summary | exact declared row; no opaque clobber (§2.11, §4.3) |
| A11 | Hermetic content-addressed everything | BLAKE2b-256 CAS and hashed flags/env (§4.1, §7.4) |
| A12 | Verifiable artifacts | manifest with proofs, pass log, target, grades, SBOM (§5.4, §12.4) |
| A13 | No GC, no RC | §0 hard constraint, §3.4, §6, `no-implicit-reclaim-check` |
| A14 | One exact machine, no runtime cost for anything knowable | target = triple + CPU features (§5.1); nothing decidable at compile time is decided at run time; no feature detection, multi-versioning, IFUNC, dynamic linking or fallback paths (§4.4, §5.4, §6) |
| A15 | The binary over the compiler | compile time is spent freely for a better binary: no optimization or feature is skipped, gated off by default or cut short for compile time or a small gain; `--opt` defaults to 4; saturation and analyses run to fixpoints, bounded only by memory and termination (§4.4) |

### 0.6 Research foundation

The 47-source adopted-results table in `docs/spec/implementation.md` §2.1 and the 2026 addendum §11 are incorporated by reference. Every adopted result MUST be realized by a normative construct in §2.6–2.11 or an obligation in §8.6; no cited result may remain unmapped.

| Source tradition | Adopted mechanism | Specification |
|---|---|---|
| Koka | row-polymorphic algebraic effects, handlers, evidence translation, effect inference | §1.3, §2.7, §2.11, §4.3 |
| Lean | dependent types, proof terms, kernel, termination metrics, tactics, NbE | §2.1–§2.5, §2.9 |
| Liquid Haskell | SMT refinement types, measures, invariants, counterexamples | §1.3, §2.3, §8.2 |
| Idris 2 | QTT multiplicities `0/1/ω`, totality by default, erased proofs | §1.3, §2.2, §3.2, §0.5 A2/A4/A5 |
| F*, Granule, and related work | contracts, graded/coeffect types, cost bounds | §1.2, §2.6, §4.5 |

---

## 1. Concrete surface syntax

### 1.1 Lexical structure

Source files are UTF-8, normalized to NFC before lexing.

```
IDENT       ::= (Letter | '_') (Letter | Digit | Subscript | '_' | '\'' | '!' | '?')*   -- not '_' alone; Subscript: ₀…₉ (log₂)
QIDENT      ::= IDENT ('::' IDENT)*
INT         ::= Digit+ | '0x' HexDigit+ | '0b' [01]+
FLOAT       ::= Digit+ '.' Digit+ ([eE] [+-]? Digit+)?
STRING      ::= '"' (Escape | !'"')* '"'
CHAR        ::= '\'' (Escape | !'\'') '\''
Escape      ::= '\\' ('n'|'t'|'r'|'0'|'\\'|'\''|'"'|'u' HexDigit{4})
Keyword     ::= one of the reserved words listed below
Token       ::= IDENT | QIDENT | INT | FLOAT | STRING | CHAR | Keyword | Symbol
Symbol      ::= '(' | ')' | '{' | '}' | '[' | ']' | '<' | '>' | '|' | '||'
              | ':' | '::' | ':=' | '=' | '=>' | '->' | '→' | '←' | '%' | '**' | '&&' | '++'
              | '+' | '-' | '*' | '+%' | '-%' | '*%' | '/' | '!' | '?' | '⊢' | '⇒' | '≤' | '≥'
              | '≡' | '≠' | '∈' | '∉' | '∧' | '∨' | '¬' | '∀' | '∃' | 'λ' | 'Π' | 'Σ'
              | '∅' | '_' | '▹' | '⌈' | '⌉' | '.' | ',' | ';' | '@' | '<<' | '>>' | '&' | '^'
```

Compilation settings are `hic`'s flags and the `proof_budget`/`solver` contracts; source files carry no directives, and `#` is not a token.

Reserved words (`hi_syntax::lexer`, `crates/hi-syntax/src/lexer.rs`) are the grammar's keywords
and the effect labels of §2.11 that are spelled as words:
`module import where as hash effect handler data type fn let let0 let1 in if then else match
with op multishot oneshot theorem lemma measure by total partial pure linear erased
unrestricted requires ensures decreases termination_by decreasing_by allocation stack flow
constant_time proof_budget solver no_race no_syscall no_alloc region borrow consume revoke
atomic revise protocol cap sess lens macro comptime quote unquote instance perform resume
handle drop tick synchronous assume refl inl inr true false min max Type Prop SProp Stream
Array io div exn alloc state net atom`
`structure`, `class`, `mutual` and `throw` are contextual: keywords only where a declaration
or an expression begins, identifiers elsewhere.

Comments:
- `// ...` to end of line
- `/* ... */` nestable block
- `/// ...` documentation (attached to next declaration)
- `//! ...` proof note (emitted into certificate)

Layout:
- Indentation-sensitive by default. Tokens `INDENT`, `DEDENT`, `NEWLINE` are synthesized.
- Explicit braces `{ ... }` are always accepted and override layout inside them.
- A `where` block opens a layout region. The module header's `where` may be followed by
  declarations at the header's own column (`module m where` then `fn f …` at column 1);
  every other `where` block is indented right of the line holding its `where` (a declaration
  whose head spans lines puts `where` on a line of its own, indented, then its block deeper).
  `where {}` is an empty block (an instance whose methods all take the class's defaults).
- A declaration, a layout block, and the arms of a `match` each set a layout column. A line
  whose first token is right of the innermost column continues the current statement (each
  binder of a declaration's telescope, its result type, effect row, contracts and `=` may each
  start such a line); a line at the column starts the next statement or arm; a line left of it
  closes the region. `then`, `else` and `in` continue the statement even at the column, so
  `else` may sit under its `if`.
- Inside `( )`, `[ ]` and `{ }` line breaks are insignificant, except that a layout block or
  `match` opened inside them sets its own column, and a type application continues onto a
  later line only right of its head's column (so the fields of `{ get : Nat⏎ put : … }` stay
  apart).
- A layout block begins where a body (after `=`, `=>`, `then`, `else`, `in`, `with`, `←`)
  starts on a new line or starts with `let`; its column is that of its first token, and its
  statements are separated by line breaks at that column or by `;`.
- Contract formulas and terms, and theorem statements, end at the end of their line.
- The lexer and the parser recover from errors: a declaration that fails to parse is skipped
  to the next line starting at or left of its column, and every lexical and syntax error is
  reported with its span and the set of expected tokens.

### 1.2 Top-level grammar

```
program
  ::= attribute* 'module' QIDENT 'where' NEWLINE INDENT? {decl} DEDENT?   -- §1.1 layout

decl
  ::= attribute* ( import_decl
                | effect_decl
                | handler_decl
                | data_decl
                | type_decl
                | fn_decl
                | theorem_decl
                | lemma_decl
                | law_decl
                | protocol_decl
                | macro_decl
                | instance_decl
                | measure_decl
                | structure_decl
                | class_decl
                | mutual_decl )
-- Any other token where a declaration begins is a syntax error listing these leading tokens.

attribute
  ::= '@' '[' attr_arg (',' attr_arg)* ']'
attr_arg ::= IDENT ( '(' attr_value (',' attr_value)* ')' )?
attr_value ::= IDENT | INT | STRING | attribute

import_decl
  ::= 'import' QIDENT ('as' IDENT)? ('hash' STRING)? NEWLINE

effect_decl
  ::= 'effect' IDENT explicit_binder* '{' op_decl* '}'
op_decl ::= IDENT ':' type ';'?

handler_decl
  ::= 'handler' ('multishot'|'oneshot')* IDENT binders? (':' QIDENT type_arg*)?
      'where' NEWLINE INDENT {clause} DEDENT
clause ::= 'op' IDENT pattern* '=>' body        -- no pattern: an operation without arguments

data_decl                                -- parameter telescope; the result type gives indices
  ::= 'data' IDENT telescope_binder* (':' type)? 'where' NEWLINE INDENT {ctor} DEDENT
telescope_binder ::= '(' mult? IDENT ':' type ')' | '{' mult? IDENT ':' type '}'
ctor ::= IDENT ':' type

type_decl ::= 'type' IDENT binders? '=' type

fn_decl
  ::= attribute* ('total'|'partial'|'pure')* 'fn' IDENT binders?
      ((':' | '->') type)? ('!' row)? ('[' grade_expr ']')?
      contracts* ('=' body)?
contracts ::= contract (',' contract)*          -- one line; commas separate contracts on it
contract ::= 'requires' formula | 'ensures' formula | 'decreases' term
           | 'termination_by' term | 'decreasing_by' tactic_script
           | 'allocation' '≤' grade_expr | 'stack' '≤' grade_expr
           | 'flow' '{' flow_clause '}' | 'constant_time' '(' term ')'
           | 'proof_budget' INT | 'solver' ('z3' \| 'cvc5' \| 'both' \| 'kernel')
           | 'no_race' | 'no_syscall' | 'no_alloc'
tactic_script ::= 'by'? '{' tactic* '}' | tactic (';' tactic)*   -- the bare form ends with its line

theorem_decl ::= 'theorem' IDENT binders? ':' (formula | type) ':=' proof
lemma_decl   ::= 'lemma' IDENT binders? ':' (formula | type) ':=' proof
law_decl     ::= '@[law]' theorem_decl          -- the attribute is the only way to state a law
proof        ::= 'by' '{' tactic* '}' | term
tactic       ::= IDENT tactic_arg*
tactic_arg    ::= IDENT | INT | STRING | term
measure_decl ::= 'measure' IDENT ':' type
macro_decl   ::= 'macro' IDENT explicit_binder* '=' body   -- §1.5: Expr parameters are syntax, others values
structure_decl                           -- an unboxed record; fields in declaration order
  ::= 'structure' IDENT telescope_binder* 'where' block_of(field)
class_decl                               -- resolved statically: no runtime dictionaries
  ::= 'class' IDENT telescope_binder* ('extends' type (',' type)*)?
      'where' block_of(field | method | class_law)   -- a method here is a default
field ::= IDENT ':' type
class_law ::= '@[law]' 'theorem' IDENT binders? ':' statement   -- no proof: every instance proves it
instance_decl
  ::= 'instance' IDENT? binders? ':' type 'where' block_of(method | law_proof)
law_proof ::= 'theorem' IDENT ':=' proof   -- the class law IDENT at this instance
method ::= IDENT pattern_atom* '=' body
block_of(x) ::= NEWLINE INDENT {x} DEDENT | '{' {x} '}'
mutual_decl  ::= 'mutual' {decl} 'end'     -- 'end' at the column of 'mutual'
explicit_binder ::= '(' mult? IDENT ':' type ')'
binders       ::= binder+
patterns      ::= pattern+
flow_clause   ::= IDENT ':' label '⇒' sink ':' label      -- label: Public | Secret
sink          ::= 'result' ('.' (INT | IDENT))* | IDENT ('.' IDENT)?   -- the result, a component of it, or an operation
cap_type      ::= 'cap' '<' QIDENT ('(' type (',' type)* ')')? (',' rights)? (',' role)? '>'
rights        ::= '0' | right ('|' right)*                 -- right ::= 'R' | 'W' | 'X'; default R|W|X
role          ::= 'iso' | 'trn' | 'ref' | 'val' | 'box' | 'tag'   -- default ref
protocol_decl                            -- one session type per role; §2.7 checks the roles
  ::= 'protocol' IDENT '{' IDENT ':' session (';'? IDENT ':' session)* ';'? '}'
session       ::= 'end' | IDENT? '!' type_atom '.' session | IDENT? '?' type_atom '.' session
                | IDENT? '⊕' '{' IDENT ':' session (',' IDENT ':' session)* '}'
                | IDENT? '&' '{' IDENT ':' session (',' IDENT ':' session)* '}'
                | 'μ' IDENT '.' session | IDENT | '(' session ')'   -- the leading IDENT names the peer role
tyvar         ::= IDENT
term          ::= expr
tactic_block  ::= 'by' '{' tactic* '}'
gradevar      ::= IDENT
```

Every top-level declaration of a module is exported: an importer reaches it as `path::name` (or by its short name through `@[open]`), its macros included. The language has no visibility modifiers; a module's interface is its declarations.

### 1.3 Types, rows, grades, refinements

```
type
  ::= 'Type' u
    | 'Prop' | 'SProp'
    | QIDENT type_arg*                  -- type constructor applied to types and index terms
    | tyvar
    | '{' IDENT ':' type '|' formula '}'
    | binder type_arrow type            -- Π / dependent function
    | '∀' forall_binder+ '.' type       -- Π over implicit erased binders: rank-n polymorphism (choices.md C16)
    | binder+ '**' type                 -- Σ / dependent pair: (x : A) ** B
    | type '**' type                    -- product A ** B: Σ over an unnamed binder; right-associative
    | mult type                         -- 0 T | 1 T | ω T: only a whole binder type or arrow domain
    | type '!' row                      -- computation type
    | type '[' grade_expr ']'           -- graded computation
    | '(' type ')'
    | cap_type                          -- §2.7
    | 'sess' IDENT                      -- an endpoint of a protocol role
    | 'Stream' '<' type ',' type ',' type '>'
    | 'Bitemporal' '<' type ',' type ',' type '>'
    | 'Array' '<' type '>'
    | 'Compressed' '<' type ',' IDENT '>'
    | 'Quantized' '<' type ',' INT ',' IDENT ',' formula '>'
    | 'Persistent' '<' IDENT ',' IDENT '>'
    | 'lens' type type                  -- the std::lens structure: Lens S A
    | type '+' type                     -- sum of types, or addition of index terms
    | type ('-' | '*' | '/' | '%') type -- index term arithmetic

type_arg ::= QIDENT | tyvar | INT | 'Type' | 'Prop' | 'SProp' | '(' type ')'
           | '{' IDENT ':' type '|' formula '}'
type_arrow ::= '->' | '→' | '=>'        -- => is sugar for nonempty row
mult ::= '0' | '1' | 'ω'
u    ::= INT                            -- levels are numerals; Type u : Type (u+1), and Type u ≤ Type v for u ≤ v

forall_binder ::= IDENT | '(' IDENT ':' type ')'   -- an IDENT alone has type Type

binder ::= '(' mult? IDENT ':' type ')'
         | '{' mult? IDENT ':' type '}'  -- implicit
         | '[' IDENT ':' type ']'        -- instance argument, named
         | '[' type ']'                  -- instance argument, anonymous (a class constraint `[Ord a]`; telescopes only, not a Π domain)

row
  ::= '{' label (',' label)* ('|' rowvar)? '}'
    | rowvar
    | '∅'
rowvar ::= IDENT
label
  ::= labelname ('<' type (',' type)* '>')?
labelname
  ::= IDENT | 'io' | 'div' | 'exn' | 'alloc' | 'state' | 'net' | 'atom'   -- §2.11

grade_expr
  ::= INT | 'ω' | gradevar | grade_expr '+' grade_expr
    | grade_expr '-' linear_grade      -- a bound is linear in the Int/Nat parameters; proved ≥ 0 where declared
    | grade_expr '*' grade_expr | '⌈' term '⌉' | '(' grade_expr ')'
    | 'min' '(' grade_expr ',' grade_expr ')'
    | 'max' '(' grade_expr ',' grade_expr ')'
linear_grade ::= INT | gradevar | '⌈' term '⌉' | '(' linear_grade ')'
               | linear_grade ('+' | '-' | '*') linear_grade   -- ⌈t⌉ linear here, not ⌈log₂ t⌉

formula
  ::= ('∀' | '∃') IDENT+ (':' type | ('<' | '≤' | '>' | '≥' | '∈') fterm)? ',' formula
    | formula ('⇒' | '=>') formula                       -- right-associative
    | formula ('∨' | '||') formula
    | formula ('∧' | '&&') formula
    | ('¬' | '!') formula
    | fterm ('=' | '≠' | '<' | '≤' | '>' | '≥' | '≡' | '∈' | '∉') fterm   -- comparisons do not chain
    | fterm                                               -- a Bool-valued term
fterm
  ::= fterm ('+' | '-' | '+%' | '-%') fterm
    | fterm ('*' | '/' | '%' | '*%') fterm
    | '-' fterm
    | IDENT (fatom+ | '(' fterm (',' fterm)* ')')         -- measure / function application
    | fatom
fatom ::= IDENT | QIDENT | INT | STRING | CHAR | 'true' | 'false' | '(' formula ')'
```

A binder's multiplicity is written before its name (`(0 n : Nat)`, `{1 x : T}`, `{ω n : Nat}`) or before its type (`(x : 1 T)`). A parenthesized binder without one is `ω`. An implicit binder of type `Type`, a sort, or a proposition is `0`. Any other implicit binder of a function declaration without one is `0` unless the function's body uses it at run time, and then `ω`, like the implicit arguments the elaborator binds for names a signature uses without binding them (`(v : Vect n Int)`). The inference is a greatest fixed point over the module: an implicit binder passed only to the function's own, or another function's, erased implicit parameters stays `0`. In a Π type or a λ, an implicit binder without a multiplicity is `ω`. The elaborator checks each declaration's multiplicities when it finishes elaborating it, and checks them again against the final signatures once the module is elaborated. A run-time use of an erased variable is an elaboration error at the use. For an implicit argument the elaborator inserted, the use is the call.

The `QIDENT type_arg*` production admits exactly the normative constructors listed in §2.10 and declared `data` families; the elaborator MUST reject any other uninterpreted head. Type arguments are terms (`Vect (n + 1) a`, `Vect 0 a`): an `INT` argument is an index, never a multiplicity, and `+` between two index terms is addition.

Products are Σ types and there is no other product type: `(x : A) ** B` is the type of pairs whose second component's type B may mention the first component x, `A ** B` the non-dependent product, and a telescope `(x : A) (y : B) ** C` is `(x : A) ** ((y : B) ** C)`. `**` is right-associative, so `A ** B ** C` is a pair whose second component is a pair, and tuples are nested pairs: the value `(a, b, c)` is `(a, (b, c))`, the pattern `(p, q, r)` is `(p, (q, r))`, and `e.1`, `e.2` project the first and second component of a pair. Checked against a Σ type, `(a, b)` is the dependent pair constructor: `a` is checked against A and `b` against B with `a` for x; otherwise a tuple has the non-dependent product of its components' types. A binder of multiplicity 0 (`(0 n : Nat) ** Vect n Int`) is an erased witness: its component is used only in types, a pattern binds it erased, `e.1` of such a pair is rejected at run time, and the pair is represented as its second component. `A + B` is the binary sum, built by `inl a` and `inr b` and taken apart by the patterns `inl p` and `inr p`; injections and pairs are values like any data (passed, returned, nested, matched with nested patterns). A handler that handles every operation of an effect E also discharges a row label over E (`state<Counter>` under `handle counting with …`).

Formulas are parsed into a tree (comparisons, connectives, quantifiers, arithmetic, applications) carried in the CST with source spans; the elaborator consumes the tree, and a diagnostic about part of a formula carries that part's span. The refinement logic is integer arithmetic with `+ - *` over integer literals and atoms (variables and measure/function applications), closed under `¬ ∧ ∨ ⇒` and quantifiers; `/` and `%` are truncating division (choices.md C1): a quotient is an atom bounded by its remainder (|a − b·q| < |b|, with the sign of a or 0), exact for constants and linear for a constant divisor; the wrapping operators and `∈ ∉` are outside it and rejected at their span. `Float` is a second sort: Float literals, variables and function results of type `Float`, and `+ - * /` and negation of Float terms (IEEE-754 binary64, round to nearest, ties to even); no operator or comparison mixes Float and Int (`%` is not defined on Float), as in programs. A comparison of Floats is IEEE-754's: NaN is unordered (every comparison with it is false except `≠`) and `-0.0 = 0.0`. The kernel decides comparisons and arithmetic of literals exactly (a NaN result is known only to be a NaN, its bits being target-dependent) and knows nothing else of Float variables and operations beyond the order: the comparisons are a partial order on the non-NaN values, and `x = x` holds exactly when `x` is not NaN. Algebraic identities are not facts of the logic — `x + 0.0 = x` (false for NaN), `(a + b) + c = a + (b + c)` and `0.1 + 0.2 = 0.3` are rejected — nor is the monotonicity of rounding; so `{x : Float | 0.0 ≤ x ∧ x ≤ 1.0}` and Float `requires` are discharged by literals (passing `0.5`) and by values carrying such facts. In the kernel's integers a Float is its 64 bits and each comparison is one of IEEE-754 ordinals (the order of the non-NaN values with `±0` at 0 and NaN above `+∞`); `smt` renders Floats in the FloatingPoint theory (`Float64`, `RNE`). A string literal is a constant atom (distinct literals are distinct strings, and the string builtins evaluate on literals) and a character literal is its code point. A quantifier ranges over a finite type (`∀ x : Fin n, …`), a bounded set (`∀ i < n, …` is `∀ i, i < n ⇒ …`, `i` ranging over the naturals; likewise `≤ > ≥`), `Nat` or `Int`, with any terms as bounds (`∀ i < len(a), array_get a i ≥ 0`); proofs skolemize existentials and instantiate universals by steps the certificate records and the kernel replays (`choices.md` C8). Membership and other domains are rejected with a diagnostic at the quantifier.

### 1.4 Expressions

Precedence (lowest to highest): `let/if/match/fn/by/handle/throw` (extend to the right) < `=>` < `->` < `|| | ∨` < `&& ^ ∧` < `= ≡ ≠ ≤ ≥ < > ∈ ∉ &` < `+ - +% -% ++ << >>` < `* / % *%` < prefix `- ¬ ! inl inr pure` < `**` < application < postfix `as ▹` < field access `.` < atom. Inside a `match` arm, outside brackets, `|` begins the next arm and is not an operator.

```
expr
  ::= atom
    | 'let' mult? IDENT '=' body 'in' body
    | 'let0' IDENT '=' body 'in' body
    | 'let1' IDENT '=' body 'in' body
    | 'if' expr 'then' body 'else' body
    | 'match' expr 'with' arm+              -- arms on their own lines align on the first '|'
    | 'fn' binder+ ('=>' | '->' | '→') body
    | 'λ' binder+ ('=>' | '->' | '→') body
    | 'by' '{' tactic* '}'
    | 'atomic' '{' block '}'                -- transactional effect
    | 'handle' expr 'with' body             -- expr: a handler, applied to its parameters if it has any
    | 'perform' IDENT ('.' IDENT)? ('(' expr (',' expr)* ')')?  -- E.op: the operation op of effect E
    | 'resume' IDENT expr ('with' expr (',' expr)*)?  -- with: the parameterised handler's new parameters
    | 'throw' expr
    | 'drop' expr
    | 'tick' expr | 'synchronous' expr
    | ('pure' | 'inl' | 'inr') expr         -- pure: a value injected into a computation
    | 'revise' '(' IDENT ',' type ')'    -- §2.7: attenuate a unique capability
    | 'revoke' '(' IDENT ')'
    | 'comptime' '{' block '}'
    | 'quote' '{' block '}' | 'unquote' atom
    | 'borrow' IDENT 'in' '{' block '}'
    | 'consume' '(' IDENT ')'
    | 'region' IDENT 'where' body           -- explicit region scope
    | ('-' | '¬' | '!') expr
    | expr binop expr
    | expr 'as' type
    | atom '.' (IDENT | INT)                 -- field access binds tighter than application
    | expr '▹' type                          -- type cast with proof
    | atom app_arg+                          -- application
app_arg ::= atom | '@' type_arg            -- '@' directly before the type: an explicit type argument

arm   ::= '|' pattern+ '=>' body
body  ::= expr | block                      -- a block when it starts on a new line or with 'let'
block ::= stmt ((NEWLINE | ';') stmt)*      -- statements aligned on the first one; ends with an expr
stmt  ::= 'let' mult? IDENT '=' body        -- scopes over the following statements
        | 'let' mult? IDENT '←' body        -- binds the result of an effectful computation
        | expr

atom
  ::= IDENT | QIDENT | literal | '(' body ')' | '(' expr ',' expr (',' expr)* ')'
    | '{' block '}' | 'refl' | 'assume' formula
    | '{' IDENT ':=' body (',' IDENT ':=' body)* '}'   -- record construction

pattern
  ::= IDENT | '_' | literal | '-' INT | ctor pattern_atom* | '(' pattern (',' pattern)* ')'
    | 'inl' pattern_atom | 'inr' pattern_atom
pattern_atom ::= IDENT | '_' | literal | '(' pattern (',' pattern)* ')'
```

### 1.5 Staging, macros, and effects notation

- `comptime { e }` evaluates `e` at compile time in a deterministic sandbox; result MUST be content-hashed into the build key. `e` is closed and pure, may call functions declared before it (its module's and its imports'), λs and the string and character builtins, and runs under a step budget with checked integer arithmetic. Its value — an integer, boolean, character or string, a data constructor applied to values, a tuple, an injection or `()` — is quoted back as source and elaborated at `e`'s type, so it replaces the expression in CORE; a function or type value is rejected.
- `macro` declarations are hygienic syntax rewriters; expansion MUST preserve source spans.
  `macro m (p₁ : T₁) … = template`: a parameter of type `Expr` is spliced as syntax (`unquote p` or `p`); a parameter of any other type is a value — the use `m a₁ …` expands to `let p₁' = (a₁ as T₁) in …`, checking the argument against `T₁` and evaluating it once, in argument order, before the template. Template binders are renamed apart; a free template name means the defining module's declaration (an imported macro's references to its module are qualified by its path) and is rejected where the use site binds it locally. Macros are exported like other declarations (`path::m`, `alias::m`, or `m` through `@[open]` or the prelude) and expand in every expression of a declaration.
- `f : A => B` is exactly sugar for `f : A ! {io, state<World> | ρ} B`, with a row variable `ρ` of its own for each `=>`: the arrow performs io and the world state, and whatever else its row variable stands for (§11 records the default row). A declaration's result is introduced by `:` or `->` only.

---

## 2. Core language: formal definition

### 2.1 CORE syntax

```
c ::= x | n | λ q x:A. c | c c | let q x = c in c
    | if c then c else c | case c of { pᵢ => cᵢ }
    | ⟨c, c⟩ | π₁ c | π₂ c
    | perform op(c) | handle c with h | resume k c
    | newregion r in c | reset r | drop x | borrow x in c
    | proof p | cast c using p | assume φ
    | tick c | synchronous c | atomic c
```

### 2.2 Environments and stores

```
Γ ::= ∅ | Γ, x : A @ q | Γ, α : Type u | Γ, ρ : Row | Γ, φ : Prop
Σ ::= ∅ | Σ, r : Region(ℓ, size, state)
σ ::= mapping from region ids to byte blocks with ownership tags
K ::= • | frame(K, c) | handler(K, h)
```

### 2.3 Static semantics

Judgments:

```
Γ ⊢ A : Type u                         -- well-formed type
Γ ⊢ ρ : Row                           -- well-formed effect row
Γ ⊢ g : Grade                         -- well-formed grade
Γ ⊢ φ : Prop                          -- well-formed proposition
Γ ⊢ p : Proof φ                       -- proof term
Γ ⊢ e ⇐ A ! ε [g] ⊣ Δ                 -- checking
Γ ⊢ e ⇒ A ! ε [g] ⊣ Δ                 -- synthesis
Γ ⊢ e₁ ≡ e₂ : A                       -- definitional equality (NbE)
Γ ⊢ ρ₁ ≤ ρ₂                           -- subeffecting
Γ ⊢ e ▹ A' ! ε' [g']                  -- subsumption
```

Key rules (normative excerpts):

**VAR-SYN**: `x : A @ q ∈ Γ` and `q` permits synthesis ⇒ `Γ ⊢ x ⇒ A ! ∅ [0] ⊣ Γ`.

**ABS-CHK**: if `Γ, x : A @ q ⊢ e ⇐ B ! ε [g] ⊣ Δ`, then `Γ ⊢ λ q x:A. e ⇐ Π q x:A. B ! ε [g] ⊣ Δ`.

**APP-SYN**: if `Γ ⊢ f ⇒ Π q x:A. B ! ε₁ [g₁] ⊣ Δ` and `Γ ⊢ a ⇐ A ! ∅ [0] ⊣ Δ'` and `mult(q, a) respects linearity`, then `Γ ⊢ f a ⇒ B[a/x] ! ε₁ [g₁] ⊣ Δ'`.

**LET-LINEAR**: `let 1 x = e1 in e2` requires `x` to appear at most once on every path of `e2`; where a linear value of a data or array type is unused on a path, `drop x` is inserted there by pass `linear-drop-insert`. Capabilities, session endpoints and region tokens MUST be consumed exactly once on every path: they are never dropped implicitly.

**BORROW**: `borrow x in e` binds `x` to a read-only view of type `View<T>` (T the type of the borrowed value, which MUST be a variable in scope) for the extent of `e`; the view MUST NOT escape: the type of `e` MUST NOT mention `View`.

**ARROW-EQ**: two arrow types are equal when their domains, codomains, multiplicities and latent effect rows are; grades are bounds checked by the grade constraints (GRADE-CONSTRAINT), not part of an arrow type's identity.

**SUBSUME**: where a function type is expected (an argument, an annotation, a function's result), a function whose latent rows are included in the expected ones may stand: `A₁ → B₁ ! ε₁ ▹ A₂ → B₂ ! ε₂` when the multiplicities and implicitness agree, `A₂ ▹ A₁` (domains contravariant), `ε₁ ≤ ε₂` and `B₁ ▹ B₂` (codomains covariant), at every nesting of arrows; every other position compares by definitional equality (ARROW-EQ), so refinements and the arguments of type constructors stay invariant. A function's representation does not depend on its row, so no coercion is inserted; calling it at the larger row performs (and must declare) the larger row. A row-polymorphic parameter is instantiated from the argument first (ROW-UNIFY), so `f : A → B ! {io | ρ}` accepts a pure argument with `ρ = ∅`. The builtin `spawn : (Int → Int ! ε) → Int → Task ! {par | ε}` bounds its row variable: `ε` names only `alloc`, `ffi`, `io`, `par`, `shared` and the operations of std::io's native `Io` (unhandled: a spawned thread starts with no handler), the effects every thread performs natively (a lock makes each output operation's bytes one unit, backend.md Memory, data and I/O) (choices.md C21).

**PERFORM**: if `op : (A) -> B` is in row `ε`, then `Γ ⊢ perform op(a) ⇒ B ! ε [1] ⊣ Γ`.

**OPERATION-NAME**: `perform E.op` (or a call `E.op args`) names effect `E`'s operation. A bare `op` is the operation of the one effect in scope declaring it; when several do, the candidates narrow to the effects the enclosing function's declared row admits (`! {E}` or a label `E.op`), then to the module's own effects, which shadow imported ones (the prelude's `Io` among them). A narrowing that would leave no candidate is skipped; two or more left is an error (`E.ELABORATE`) naming them. Handler clauses and rows have no enclosing row: their bare names narrow by ownership only.

**HANDLE**: handler answer type MUST refine the operation result type; `resume k` has multiplicity `1` unless the handler is declared `handler multishot h`, in which case `k` is unrestricted and its continuation worker may be invoked repeatedly.

**REFINE**: `{v : A | φ}` elaborates to `Σ (v : A). Proof φ`, with `p` produced by the solver and rechecked by the kernel.


**IMPREDICATIVITY**: `Prop` is impredicative and proof-irrelevant; `SProp` is strictly proof-irrelevant: any two inhabitants of an SProp type are definitionally equal (variables, constants and constructor applications of an SProp type convert). Matching on a proof (or its recursor) may produce a value of a `Type` only for an SProp family with no constructors or a Prop family that is a syntactic subsingleton (at most one constructor, each field a proof or occurring in the constructor's result indices); every other propositional family eliminates only into propositions, and its recursor's motive returns its own sort.
**ROW-UNIFY**: rows are unordered, idempotent multisets of labels with optional tail `ρ`. Unification uses ACUI matching; failure is a diagnostic with the conflicting labels.

**ALGEBRAIC-RECONSTRUCTION**: effect-row inference MUST use algebraic reconstruction with the 2026 completeness theorem as its acceptance criterion; ACUI matching is the implementation of that solver, not a heuristic substitute.

**ROW-INFER-ORDER**: a function that declares no row (neither `! row` nor a `T ! row` result) has the least row its body performs, whatever the order of the module's declarations: functions are elaborated callee first, by strongly connected components of the call graph, and the members of a recursive component are re-elaborated with the rows inferred so far until no row grows.

**GRADE-CONSTRAINT**: grade constraints are semiring inequalities over Nat/ω, decided by the kernel's arithmetic prover for every value of the grade variables (Nat-valued). `⌈t⌉` is `t` when `t` is linear arithmetic; `⌈log₂ t⌉` is computed for a constant `t` and is otherwise an unknown with the true facts the prover may use: it is non-negative, 0 for `t ≤ 1`, monotone, and one smaller at an argument `u` with `1 ≤ u`, `2u ≤ t + 1` and `u < t` (a truncating division by a positive constant is an unknown bounded by its quotient facts); any other `⌈…⌉`, or a grade variable that names nothing, is a hard error — never a default value. Unsatisfiable constraints are a hard error.

**RESOURCE-CONTRACT**: `allocation ≤ g` bounds the arena bytes one call allocates and `stack ≤ g` the activation frames of HILANG functions one call occupies at its deepest, its own included (builtins run inline); `g` may name the function's Int and Nat parameters. Both are measured from the elaborated body over the call graph: an array costs a length word and a word per element, a boxed constructor a word per field plus a tag word when its type has several constructors, a call the callee's declared bound at the call's arguments or else the callee's own measure; sequencing adds allocations and takes the deeper stack, a branch the dearer side under its condition. Every path's amount, an affine expression in the parameters under its branch conditions, MUST be proved within `g` by a replayed certificate under the parameters' refinements and the `requires` clauses. A call of a member of the function's recursion group costs that member's declared bound (the induction hypothesis, sound by the group's termination measure); a recursive callee with no bound has no stack bound and an allocation bound only when no activation allocates. Closures, calls of function values, operations of handlers not known at the call, non-affine lengths and copies of shared arrays have no static bound. `no_alloc` is `allocation ≤ 0` together with a row without an `alloc` effect; `no_syscall` excludes `io`, `net` and `sbi`, `no_race` excludes `shared` and `atom`, whatever their arguments. A contract that does not hold is rejected at the expression responsible.

**TERMINATION**: every recursive definition MUST have a metric `μ` in a well-founded order (`decreases μ` and `termination_by μ` are the same contract; given both, they MUST agree); `decreasing_by` runs its tactics on each decrease goal of the recursive calls (the caller's metric non-negative, the callee's lexicographically smaller) and the kernel checks the proofs they build, which the module keeps and the kernel checks again on admission; a `decreasing_by` with no goal to prove (no recursive call, or structural descent) is an error. A quotient in a recursive call's argument (`n / c` for a positive constant `c`, `n >> k`) is an unknown bounded by its quotient facts, so halving recursion decreases its linear metric. Mutually recursive functions (a strongly connected component of the saturated-call graph, written in a `mutual … end` block) are checked together: each member gets a measure — its `decreases` metric, or one found by search among its inductive and Int/Nat parameters — all structural or all linear, and every call between members MUST pass a strict subterm of the caller's measured argument (structural, across the types of a mutually inductive block and through nested occurrences: an array element `array_get xs i` is a strict subterm of `xs` when `0 ≤ i < array_len xs` is proved under the call's path condition) or make the callee's metric at the call's arguments lexicographically smaller than the caller's while the caller's is non-negative (linear, proved under the call's path condition). A structural measure MAY break ties with a linear metric (`decreases (xs, array_len xs - i)`, or found by search when no plain measure works): a call that passes the measured argument itself MUST then make the metric lexicographically smaller. A method call of a known instance counts as a call of the instance's method.

**TOTALITY**: a function is exempt from the termination obligation only by `div` in its effect row or the `partial` modifier, which declare that it may not terminate; a function declared `total` with either is rejected (`total` promises the termination they disclaim).

**NBE**: definitional equality is decided by normalization by evaluation into a semantic domain: β, ζ (let), ι (match, `if`, projections and recursors on constructors), δ (unfolding of total pure definitions unless the unfolding gets stuck on a neutral argument), arithmetic on literals, η for functions and for structures (a value of a structure equals its constructor applied to its projections), and proof irrelevance. Values are read back to a canonical form and compared. The normalizer is outside the trusted kernel.

**DATA**: `data D (x₁ : T₁) … : Type u where C : …` declares an inductive family. A telescope position is a parameter when every constructor's result has that very variable there, an index otherwise; a constructor's type abstracts the parameters and the index variables it mentions as erased implicit arguments. Each constructor MUST build D with the parameters in place, every field MUST live in D's universe (the least sufficient universe is inferred when none is declared), and D MUST occur only strictly positively. Families that occur in each other's constructor fields form a mutually inductive block (written in a `mutual … end` block); the members MUST share their parameters, the positivity check covers every member, and each member's recursor `D.rec` is the joint one: one motive per member, one minor premise per constructor of the block. A member MAY occur nested: as the element type of an `Array`, or as an argument of another inductive family `F` at one of `F`'s parameters — never at an index, and never depending on the constructor's own arguments — when `F`'s constructors, instantiated at those arguments, use them only strictly positively in turn (`Node : a -> List (Rose a) -> Rose a`). Such an occurrence `F As` is an auxiliary member of the block (the translation of nested to mutual inductive types) with its own motive and minor premises in the joint recursor and its own recursor `D.rec_j`; an `Array` field gets no hypothesis. A match on a family excludes constructors whose indices cannot equal the scrutinee's from coverage and checking.

**STRUCTURE**: `structure S (params) where f₁ : T₁ … fₙ : Tₙ` is the single-constructor family `S.mk : (f₁ : T₁) → … → (fₙ : Tₙ) → S params`; later field types may mention earlier fields. Each field has a projection `S.fᵢ : {params} → (self : S params) → Tᵢ[fⱼ := S.fⱼ self]`, generated by the elaborator and admitted by the kernel only in the form `match self with | S.mk f₁ … fₙ => fᵢ`. `{ f₁ := e₁, … }` builds `S.mk` (S from the expected type, or the one structure with exactly those fields), evaluating the initializers in the order written; `e.f` and `e.i` (1-based) project.

**CLASS / INSTANCE**: a class is a structure whose fields are its superclass instances (`toD : D a` for `extends D a`) followed by its methods; its projections take the instance as an instance argument (`[self : C a]`), and a method is called by its bare name. `instance name? binders : C T where m args = e` defines the function `name.m` per method (a missing method takes the class's default; without one the instance is rejected) and `name : binders → C T`, the constructor applied to the superclass instances and the methods. An argument for an instance binder is resolved at elaboration by a deterministic depth-bounded search: the locals of a class type and their superclass projections, innermost first, then the instance table in declaration order, recursively for the matching instance's own instance binders. Two instances of a class whose heads unify overlap; the later one is rejected where it is declared, so a goal has at most one global solution. No instance matching is an error at the use. A constrained function writes its constraints as instance binders, named (`[o : Ord a]`) or anonymous (`[Ord a]`, used only through resolution); type variables a constraint mentions without binding are implicit arguments.

**LAWFUL CLASSES**: a class may state laws, `@[law] theorem name binders : φ` in its body, whose formula calls the methods by their bare names (a method a formula applies without its instance takes the one in scope: the class's own instance in a law, an instance binder or a superclass projection of one in any other formula). A law is the theorem `C.name` (no proof) over the class's parameters, the instance `[self : C params]` and its binders; the class lists its laws. Every instance proves every law of its class at itself, as the theorem `inst.name` declared right after it — by its `theorem name := proof`, else automatically; a law it does not prove rejects the instance there. The kernel derives each proof's statement from the law at the instance, requires the instance to list one proof per law, its superclass instances to be lawful before it, and the constructor of a class with laws to appear only as an instance's body, so every value of a lawful class is an instance's. A proof uses a law (or any theorem) by directed instantiation: `have (law a₁ … aₙ)` adds its premises ⇒ its statement at those arguments (`_`, or arguments left out at the end, range over the quantified variables of the parameter's type; `x.i` names field i of a case on x); an argument of a lawful class must be a quantified variable, an instance whose law proofs precede the proof (applied to such arguments), or a superclass projection of one, so no instance relies on its own laws. `induction x g…` generalizes the variables g: each induction hypothesis is then a law over them, instantiated by `have (ih …)`. `congr` proves `f(a…) = f(b…)` from the equations of the differing arguments. `simp` unfolds a method of a known instance (also one with instance parameters) to the instance's definition.

**SPECIALIZE**: after admission, monomorphization copies every function and family per tuple of concrete type and instance arguments it is used at, erases multiplicity-0 arguments, and reduces a method projection of a known instance to a direct call of the instance's method. Instances and class projections are generated only where a value of a class type remains at run time; a program whose instance arguments are all resolved has no dictionaries.

### 2.4 Dynamic semantics (abstract machine)

State: `⟨c, σ, R, K⟩` where `c` is CORE, `σ` the region store, `R` the region stack, `K` the continuation.

Rules:

- `⟨(λx.c) a, σ, R, K⟩ → ⟨c[a/x], σ, R, K⟩`
- `⟨let q x = v in c, σ, R, K⟩ → ⟨c[v/x], σ, R, K⟩`
- `⟨perform op(v), σ, R, handler(K,h)⟩ → ⟨h.op(v,k), σ, R, K'⟩` where `k` is a linear continuation token
- `⟨reset r, σ, R, K⟩ → ⟨unit, σ', R', K⟩` where `σ'` releases all allocations in `r`
- `⟨drop x, σ, R, K⟩ → ⟨unit, σ', R', K⟩` where `x`'s storage is reclaimed deterministically
- `⟨borrow x in c, σ, R, K⟩ → ⟨c[v/x], σ, R, frame(K, release_view v)⟩` where `v` is a read-only view token that expires when the frame is popped.

There is **no rule** for tracing collection or reference counting. Any implementation that introduces one is non-conformant.

### 2.5 Proof kernel and certificates

The kernel checks proof terms in a small language:

```
p ::= refl | sym p | trans p p | congr p | assumption φ
    | smt_cert(hash, solver, proof_bytes) | induction p
```

A certificate names atoms by their canonical text, so it is stated in the names of the declaration that records it: importing a module renames the certificates of its proofs with its declarations (the goal, hypotheses and terms of the payload, and the goal and environment digests recomputed). Renaming adds no trust; the kernel replays the renamed certificate against the goal it derives.

Certificate CBOR schema (canonical CBOR only):

```
{
  "version": 1,
  "source_hash": bytes32,
  "goal_hash": bytes32,
  "solver": "z3" | "cvc5" | "kernel" | "external",
  "proof": bytes,
  "checker": string,
  "environment_digest": bytes32
}
```

The kernel MUST recheck every certificate before admission. Solver output alone is never trusted.

### 2.6 Grade algebra and coeffects

Grade instances MUST form ordered semirings `(G, ≤, +, ·, 0, 1)`:

The carrier is `G = {0, 1, ω} ∪ Nat ∪ {(a,b) | a,b ∈ G}` with `g₁ · g₂` for sequential composition, `g₁ + g₂ = max(g₁,g₂)` for worst-case branches (profile weights give the expected case), `0` for no cost, and `1` for one unit.

Grades are represented by a unified `Grade<Base>` structure with two views (coeffect annotations and graded modal arrows) and a proven translation between them. `GRD` stores both views; the pass manager reads whichever is cheaper to evaluate.

| Instance | Carrier | Meaning |
|---|---|---|
| `Cost` | Nat ∪ {ω} | instructions/comparisons |
| `Stack` | Nat ∪ {ω} | activation frames |
| `Alloc` | Nat ∪ {ω} | bytes in regions |
| `Footprint` | Nat ∪ {ω} | peak live memory |
| `Energy` | Nat ∪ {ω} | estimated joules |
| `Bandwidth` | Nat ∪ {ω} | bytes transferred |
| `Latency` | Nat ∪ {ω} | cycles/time |
| `Privacy` | ε, δ pairs | DP budgets |
| `Reliability` | retry/timeout/failure triples | failure budgets |
| `MultiShot` | 1 or ω | continuation resume multiplicity |
| `Diversity` | Nat | number of equivalent variants |
| `Secret` | information-flow lattice | secret-flow grade |
| `Time` | Nat ∪ {ω} | WCET cycles |
| `Size` | Nat ∪ {ω} | code bytes |

Coeffect context `Δ` maps variables to grades describing how often the environment may use them. Weakening/contraction MUST respect the semiring and QTT multiplicities. Grade inference emits constraints solved by LP with SMT fallback for `⌈…⌉` terms. Unsatisfiable constraints are hard errors.

Domain-specific grade instances (including `TokenCost`, `kvcache`, `warp_div`, `Gas`, `II`, `Synthesis`, `Shift`, `Isolation`, `Fairness`, `Quantized`, `EPRCost`, `Compressed`, `Storage`, `Timing`, `Area`, `Buffer`, `SafetyChecks`, and `privacy`) MUST declare their carrier and semiring operations in `choices.md` before use. They are subject to the same ordered-semiring laws as the built-in instances.

### 2.7 Sessions, protocols, and capabilities

```
S ::= p!A.S | p?A.S | p⊕{l:S,…} | p&{l:S,…} | end | μX.S | X
dual(!A.S) = ?A.dual(S) ; dual(⊕{l:S}) = &{l:dual(S)}
```

A `protocol P { r₁ : S₁; …; rₙ : Sₙ }` declares n ≥ 2 roles with their local session types. `p` names the peer role of an action; it may be omitted when the protocol has two roles. Payload types are elaborated as types; recursion is equi-recursive (`μX.S` is its unfolding) and MUST be guarded. `sess r` is the type of an endpoint of role r, in r's initial state.

Well-formedness rules:

1. Channel endpoints are linear resources: each endpoint's session state is threaded through the function in evaluation order, and an endpoint may be handed on (to a callee, a data structure or the result) only in the state its type `sess r` describes. A session operation takes the endpoint as an extra first argument, ahead of the operation's declared parameters; a receive given only the endpoint returns the operation's result type.
2. A send (an operation given one payload) is admitted only in `!` state, with a payload of the protocol's type; a receive only in `?` state. A selection passes a nullary constructor whose name is a label of the `⊕` state; in a `&` state the label is received by an operation given only the endpoint and MUST be matched at once, with exactly one arm per offered label, each continuing in its branch.
3. Branch/choice labels MUST be disjoint, and a selection's labels MUST equal its peer's offer (exhaustive).
4. The branches of a conditional and the arms of a match MUST leave every endpoint in the same state (a branch that throws agrees with any); every endpoint MUST end in `end` or be handed on (no orphan messages). A closure MUST NOT capture an endpoint. `channel_new n` makes an endpoint (its type MUST be `sess r`); `channel_peer c` is the endpoint of the other role of c's binary protocol and MUST be taken before c is used.
5. Compatibility (progress and no orphan messages) is checked on the declaration by exploring the synchronous product of the roles: a send meets its peer's receive with the same payload type, a selection meets an offer of the same labels, every reachable configuration in which some role has not ended can step, and no role waits on or sends to a role that has ended. For two roles this is duality up to unfolding.
6. Consensus protocols additionally carry `FaultModel` and `Guarantee` refinements (Verdi/IronFleet style).

Capabilities:

- No ambient authority. Every device, MMIO range, interrupt, syscall wrapper, network action, and subagent delegation MUST be a `cap<…>` argument. No term builds a capability: it comes from a parameter (the platform grants the entry's) or from `revise`.
- `cap<Resource(index…), Rights, Role>` names the resource, the rights (a set of `R`, `W`, `X`; `0` for none) and the role. A capability may be used where one of the same resource with fewer rights and a weaker role is expected; an effect operation or function that needs authority takes the capability as a parameter, so the argument check is the rights check.
- Role lattice (deny capabilities): `iso` (unique), `trn` (unique writer), `ref` (aliasable within its holder; the default), `val` (immutable shareable, at most `R`), `box` (readable shareable, at most `R`), `tag` (identity only, no rights). `iso` may become any role, `trn` any but `iso`, `ref` and `val` only `box` or `tag`, `box` only `tag`. Unique (`iso`, `trn`) capabilities MUST be bound with multiplicity `1`.
- `revoke(c)` ends the authority of a unique capability c (typestate: any later use of c is rejected); `revise(c, T)` trades a unique c for the capability type T, which it MUST subsume (attenuation only); `consume(x)` is x and ends x's lifetime on its path. Capabilities have no runtime value.
- Memory-mapped I/O (freestanding targets only; choices.md C20): `mmio_read8/16/32/64 c a`, `mmio_write8/16/32/64 c a v` and `mmio_barrier c` (`! {mmio}`) need a live `cap<MMIO(base, len), …>` variable `c` granting R (read), W (write) or either (barrier); `base ≤ a`, `a + w ≤ base + len` and `a mod w = 0` are proof obligations. Each access is one volatile machine load or store of its width, never removed or reordered with another access, fence or call.
- The SBI builtins run only while the function holds a live `cap<SBI>` granting `X` (one not yet revoked, revised, consumed or handed on as a unique value).
- A textual string from untrusted data MUST NOT grant authority (`hiagentsec`).

### 2.8 Refinement provenance, temporal, and bitemporal types

- `lineage<K,V>` carries a semiring provenance annotation; `forgery-prevent` MUST reject user code that modifies or fabricates provenance.
- `temporal<LTL>` properties are checked by runtime monitors generated from the spec; `tla<Spec>` models are validated by TLA-style model checking.
- `Bitemporal<T,ValidTime,TxTime>` distinguishes truth in the world from recorded belief. Query operators `asOf`, `validAt`, and `bitemporalAt` MUST return distinct types.

### 2.9 Proof automation

Allowed tactics: `omega`, `linarith`, `smt`, `cegis`, `simp`, `rewrite`, `unfold`, `exact`, `induction`, `cases`, `refl`, `assumption`, `have`, `congr`, `intro`. `unfold (f a₁ … aₙ)` unfolds that application (a builtin's by its axioms) whether or not its case is decided, reverting the hypotheses that mention it into the goal first; `intro x` proves a universal `∀ v ∈ [lo, hi], φ` by φ at a fresh `x` with `lo ≤ x ≤ hi` (the kernel rule `intro`). `have (law a₁ … aₙ)` takes sums and differences as arguments, an Int for a Nat parameter under the premise that it is non-negative, and the builtin law `string_ext s t` (strings are extensional: `string_eq s t = 1`, or their lengths differ, or some byte differs). The refinement logic has no coinductive predicates, so there is no coinduction rule; proof search over tactic scripts (§ mcts-proof-search) and synthesis from sketches and components (§48) are passes and tools, not tactics.

The arithmetic tactics are distinct decision procedures whose certificates the same kernel replays: `linarith` refutes over ℚ (Farkas combinations; integrality only tightens strict comparisons), `omega` decides linear integer arithmetic completely (cuts, splits, the Omega test) without instantiating universal hypotheses, `smt` asks the external solvers (the declaration's `solver` contract, else the installed one of z3 and cvc5; it fails when none is installed) and searches the kernel certificate from their unsat core, reporting their model as a counterexample, and `cegis` instantiates universal hypotheses counterexample-guided (`choices.md` C8). `induction x` works over `Nat` and every inductive type or family, building the motive from the goal; `cases x` is case analysis. `simp` rewrites with the named laws, the hypotheses (the induction hypothesis included) and the equation lemmas of total recursive functions, simplifying each case under its condition; `exact l` closes a goal by the laws `l`. A proof with no tactics left is completed automatically (hypotheses, the automatic decision procedure — omega with quantifier instantiation by E-matching, functional congruence and product lemmas — simplification, case analysis on data variables).

Automation rules:

1. Neural/LLM/MCTS provers propose proof terms or tactics only.
2. Every proposal MUST be rechecked by the kernel before admission.
3. Failed attempts are stored with diagnostic proofs for `failed-attempt-reuse`.
4. Examples elaborates to refinements; example consistency is not correctness (`synthesis-soundness-check` is mandatory).
5. Proof budgets (`proof_budget n`) bound search deterministically: a declaration's tactic proofs take at most n search steps (a tactic, a rewrite attempt, a refutation node).

### 2.10 Built-in type constructors

The following constructors are normative built-ins and MUST be recognized by the elaborator and kernel:

`Vect`, `Fin`, `List`, `Array`, `Stream`, `Matrix`, `SparseTensor`, `Compressed`, `Quantized`, `Persistent`, `Bitemporal`, `Lens`, `Option`, `Result`, `Σ`, `Π`, `cap`, `sess`, `protocol`, `region`, `effect`, `Proof`, `Measure`, `Reliability`, `FormalPower`, `Shift`, `Qubit`, `QCode`, `Analog`, `MixedSignal`, and the sum constructor `+`.

`Vect`, `Fin`, `List`, `Option` and `Result` are inductive families declared by the standard library (`std::vect`, `std::fin`, `std::list`, `std::option`, `std::result`) and in scope through the prelude (Appendix B); `SparseTensor Index Format T` and `Quantized T bits Scheme eps` are families of `std::sparse` and `std::quantized`, used after importing them; the others are provided by the compiler.

User-defined constructors MUST be canonicalized into one of these kinds or be rejected.

`Array T` (also written `Array<T>`) is the type of arrays of T: one machine word per element (an Int, Nat or Bool value; a Float's IEEE-754 bits; a String's or data value's pointer). Bare `Array` is rejected. The builtins `array_new n x` (n copies of x), `array_len`, `array_get` and `array_set` take T as an erased implicit argument and are monomorphized away (choices.md C13).

### 2.11 Standard effect-label catalog

Any label orders rows by inclusion. The following labels also have built-in semantics:

`io` (standard output and the operating system; excluded by `no_syscall`), `ffi` (a call of a C function, §5.6), `div` (possible non-termination; exempts the function from the termination check), `exn<E>` and `throw` (abnormal exit), `alloc` (heap allocation; excluded by `no_alloc`), `state<World>` (the world-passing state of effectful arrows), `net` and `sbi` (system and supervisor calls; excluded by `no_syscall`), `atom` (atomic blocks) and `shared` (shared memory), both excluded by `no_race`, and `par` (spawning threads). `io`, `div`, `exn`, `alloc`, `state`, `net` and `atom` are reserved words; the others are identifiers.

Labels MAY mention term-level refinements and grades (for example `exn<E(v)>`); the row solver MUST handle dependent labels.


---
## 3. Memory model (no GC, no RC)

### 3.1 Regions

- Every dynamic allocation belongs to exactly one region.
- A region has `base`, `size`, `alignment`, `state ∈ {Open, Sealed}`, and a linear `RegionToken`.
- `region r where e` opens `r`; exiting resets it. `reset r` is the only deallocation operation for bulk storage. When `e`'s value may hold memory the region allocated, exiting evacuates it first: the objects the value reaches in the region are copied once each (sharing is preserved), slid down to the region's base, and the region is reset just past them; the allocation grade of such a region is three times its body's plus 16 bytes (the copies, a forwarding bitmap of one bit per word, the result slot). A closure is copied with what it captured; a value holding a channel endpoint or a shared array, which other threads may hold, keeps the region's memory.
- `drop x` deallocates a single unique linear value at its last use (§3.2).
- Allocation addresses are unspecified, and an allocation no value, call, store or result can reach is unobservable: an implementation may elide it, with its stores and its arena-exhaustion trap (choices.md C2). Resource grades bound the allocations the source performs, so they remain upper bounds.

### 3.2 Ownership and multiplicity

| Multiplicity | Runtime representation | Reclamation |
|---|---|---|
| `0` | none | n/a |
| `1` | owned pointer/value with linear token | `drop` at last use when unique |
| `ω` | copyable value | never dynamically reclaimed unless inside a region |

Linearity restricts the future: a `1` binder is consumed at most once. It does not make its value unique: QTT admits an unrestricted value at a linear parameter (`1 ≤ ω`), so other bindings may still refer to it. **Uniqueness** is the guarantee about the past that in-place reuse needs — no other reference to the value exists (Marshall, Vollmer & Orchard, *Linearity and Uniqueness: An Entente Cordiale*, ESOP 2022). A value is unique when it is

- fresh: built by an allocating array or matrix builtin, a closure, or a constructor, pair or injection whose owned components (the fields declared at multiplicity `1`, every component of a pair or injection) are unique;
- received through a unique binding: a linear binder bound to a unique value — a `let 1`, a linear parameter every call passes a unique value, a linear pattern variable of an owned field of a unique scrutinee; or
- the result of an in-place update of a unique array, or of a call of a function every result of which is unique.

Binding a value at `ω` shares it irreversibly. Which linear parameters are unique is the greatest fixed point of "every call passes a unique value" over the program's direct calls, after each direct call that passes a shared value to a linear parameter is redirected to a clone of the callee whose parameters are not unique (so one shared caller does not make every caller copy); a function a caller outside them may reach (the entry, an exported or externally linked function, one with an attribute, one used as a value or partially applied) has none. QTT linearity together with uniqueness proves alias freedom: an update of a unique array (`array_set`), its release at its last read, and an atomic section whose arrays are all unique act in place; an update of a value that is linear but shared copies it, as `array_set` always may. The kernel computes the uniqueness facts and rejects any in-place form acting on a value that is not unique; allocation grades count an update of a unique array as free and any other as a copy. A match on a unique local may build the constructor an arm returns in the matched cell (cell reuse): the arm's pattern read the old fields, the new value is of the same data type with no more fields, the arm evaluates at most one such construction and refers to the scrutinee nowhere else; the kernel re-checks every match so marked.

### 3.3 Representation

- Small integers: tagged immediates where `Fin n` refinement permits.
- Sums: tag + payload; sentinel encoding permitted only with proof that the sentinel is outside the valid range.
- Floats: IEEE-754 with explicit rounding-mode refinements.
- Arrays: descriptor `{base, len, stride, region_id}`.
- Closures: code pointer + environment in a linear region; no heap-allocated closure objects outside regions.

### 3.4 Forbidden mechanisms

- No tracing collector.
- No reference counts.
- No finalizers.
- No write barriers.
- No root scanning.
- No conservative stack scanning.
- No safepoints.

Pass `no-implicit-reclaim-check` MUST reject any IR containing these.

---

## 4. Compiler architecture

### 4.1 Query engine

```rust
// crates/hi-query/src/key.rs, engine.rs
pub struct Key {
    pub kind: String,
    pub inputs: Vec<Hash>, // canonical, sorted
    pub version: u64,
}

pub struct Evidence {
    pub hash: Hash,
    pub deps: Vec<Hash>,
}

pub struct QueryResult {
    pub value: Vec<u8>,
    pub evidence: Evidence,
}

pub trait QueryHandler: Send + Sync + 'static {
    fn compute(&self, ctx: &Context<'_>, key: &Key) -> Result<Vec<u8>, QueryError>;
}
```

Rules:

- All query results stored in CAS keyed by BLAKE2b-256 of canonical CBOR of `Key`.
- Dependencies tracked via `ctx.read(hash)` and nested `ctx.run(...)` calls; invalidation is content-based, with automatic cycle detection.
- Each key is single-flight (`DashMap` + `Condvar` deduplication: concurrent Rayon callers of one key compute it once); output MUST be independent of scheduling.
- The store (`crates/hi-query/src/store.rs`) is file-based: zstd-compressed blobs under `objects/<hash>`, the query index under `refs/<key-hash>` (value and evidence addresses); writes are atomic (temporary file and rename). An empty cache directory keeps the store in memory for one compilation.
- Persistent query spine (`crates/hi-mir/src/spine.rs`), per function, every input the CAS address of a blob: `EGraph(functionText, lawSet, target+cpu, pureCallees; version) -> e-graph blob`, `Saturate(egraphHash; ruleVersion) -> saturated blob + rule claims`, `Extract(saturatedHash, costTable; version) -> function text`, `CFGEquality(functionText, calleeCallClasses; version) -> function text + report`, `Optimize(functionText, context; version) -> function text + report + validation records`, where the context is the target, CPU, optimization level, law set and, per callee, its current text hash, purity, mod/ref summary and call class. Re-saturation is incremental per function e-graph across rule versions: a newer rule version continues from the e-graph an older one saturated. Extraction minimizes per-target latency then work (`op_cost`), ties broken by class index.

### 4.2 IR layers

Each IR layer is the data structure of the crate that produces and consumes it; there are no parallel schema structs. `crates/hi-base/src/lib.rs` holds the shared vocabulary:

```rust
#[repr(u8)]
pub enum IrKind { Surf = 0, Core = 1, Elab = 2, Mir = 3, Lir = 4, Obj = 5 }
pub struct Span { pub file: Hash, pub lo: u32, pub hi: u32 }
#[repr(u8)]
pub enum Mult { Erased = 0, Linear = 1, Unrestricted = 2 }
#[repr(u8)]
pub enum GradeOp { Zero, One, Inf, Add, Mul, Ceil, Min, Max, Var }
// Module is the unit passed between passes; hash is Hash::bytes(&data).
pub struct Module { pub ir: IrKind, pub data: Vec<u8>, pub hash: Hash }
```

| Layer | Representation | Invariants (enforced by) |
|---|---|---|
| `SURF` | `hi_syntax::File` (`crates/hi-syntax/src/cst.rs`) | concrete syntax with exact source spans; no typing semantics |
| `CORE` | `hi_kernel::ast::ModuleData` / `hi_kernel::ast::Term` (`crates/hi-kernel/src/ast.rs`), canonical CBOR on the wire (`hi_kernel::encode_module_data`) | well-typed and proof-checked (`hi_kernel::check`) |
| `ELAB` | CORE with every metavariable solved and every constraint discharged | as CORE |
| `MIR` | `hi_mir::Module` / `hi_mir::Function` (`crates/hi-mir/src/types.rs`) in SSA form | first-order (`check_inst`), monomorphic through the uniform 64-bit word representation, region-explicit (`verify_regions`), proof-free, value-typed (`verify_types`), SSA (`verify_ssa`) |
| `LIR` | the same types after `destroy_ssa` and `allocate` | no dependent types or effect rows (`validate_module`), register-typed (`check_lir_types`) |
| `OBJ` | the ELF or Wasm image `hi-codegen` emits, with the manifest note | proof chain recheck (`himanifest` / `hi-manifest`) |

Effect lowering and grade decisions happen inside the backend's CORE→MIR build stage; they are not separate layers.

### 4.3 Pass framework

```rust
// crates/hi-domains/src/registry.rs
pub enum PassStatus { Transformed, Checked, Domain, Declined, Unverified }
pub enum Relation { Identity, KernelReadmitted, ProofErased, BackendValidated }

pub struct PassOutcome {
    pub module: Module,
    pub status: PassStatus,
    pub reason: String,
    pub artifact: Vec<u8>,
    pub diagnostics: Vec<CoreDiagnostic>,
    pub fields: BTreeMap<String, serde_json::Value>,
}

pub struct PassResult {
    pub name: String,
    pub outcome: PassOutcome,
    pub relation: Option<Relation>,
    pub certificate: Option<Certificate>,
}
```

A pass only computes. `execute_pass` (`crates/hi-domains/src/registry.rs`) checks the preconditions, runs the pass, checks the postconditions, and issues the pass certificate itself: its proof is the canonical record of the pass name, the relation, and the content addresses of input, output and artifact. The certificate is accepted only when `check_pass` (which shares no code with the pass) recomputes that record from the input and output bytes and re-establishes the relation from them:

| Relation | Used for | Checker |
|---|---|---|
| `identity` | checks and analyses (status `checked`, `domain`) | output bytes equal input bytes |
| `kernel-readmitted` | CORE mid-end rewrites (`crates/hi-core/src/midend.rs`) and domain transforms (`crates/hi-domains`) | `hi_kernel::check` re-admits the output |
| `proof-erased` | `check-erasure` | the input is admitted and the output is its `hi_core::erase_proofs` |
| `backend` | backend passes | the backend stages' validation claims re-check from their payloads (`hi_cert::ReflCert::verify`) |

A pass result has one status, recorded in the manifest: `transformed`, `checked`, `domain`, `declined` (with its reason; no certificate) or `unverified` (a backend lowering stage whose validation record is marked unverified: no proof validates it and it cannot be undone; reason recorded, no certificate — an unproved optimization is undone instead). A rewrite whose relation does not hold is refused: the module is kept and the pass is declined with the checker's reason. A certificate relying on a claim that is not a proof (any relation without a checker) is rejected (`cert.ErrNotProof`) and fails the compilation, as does a backend record that changes a function without a claim and is not marked unverified. Every pass of the inventory is implemented by one mechanism (`docs/reference/pass-classification.md`): a frontend check re-run on CORE, a CORE rewrite, a domain analysis of the module's trace data, a backend stage, or none — then it is declined with "no implementation on HILANG CORE". `hic` prints the counts per status.

Pass manager rules:

1. Topologically sort passes by declared dependencies (`Registry.Order`); among ready passes the document order decides.
2. Each pass result MUST carry a certificate checked as above, or be recorded as declined or unverified with its reason, or fail with a structured diagnostic.
3. A pass MAY decline a function; reason MUST be recorded in the manifest.
4. `--opt=0` disables optimization passes but keeps all checks and the mandatory lowerings: proof erasure and the uniqueness-based in-place update (`inplace-update`: an update of a uniquely owned array, or a constructor built in the cell of the unique value its match consumed, reuses its memory), which fixes a program's asymptotic cost, so every level runs such a program in the same complexity; the default is `--opt=4`, every pass (A15). A level's plan (`passes.Plan`) runs a backend pass exactly when the backend runs one of its stages at that level (`backend.StagesAt`).
5. A pass MUST NOT decline or truncate work for compile time or a small expected gain (A15); only memory bounds, termination bounds and binary cost models may limit it.

### 4.4 Optimization contract

- Built-in rewrites enter the e-graph only when each instance is BDD-proven or satisfies the magic-division hypothesis; user laws enter as kernel-proved.
- Extraction minimizes per-target latency then work (`opCost`); ties broken by class index.
- Superoptimization candidates MUST be validated under the function precondition.
- No transformation may introduce GC, RC, write barriers, finalizers, or safepoints.
- No transformation may introduce run-time work whose inputs are known at compile time (A14): CPU-feature checks, dispatch between code versions for different machines, or guards for facts that are already proved. Instruction selection MUST use the target CPU's features (§5.1) and MUST NOT emit a fallback for machines without them.
- The four mandatory optimizer capabilities from `implementation.md` §11.2 are `cfg-egraph`, whole-module e-graph inlining, tensor rewrite rules, and persistent/versioned e-graphs. LLM-guided strategy/rewrite synthesis is **optional** and disabled by default; it is enabled only by `--llm-strategy` recorded in `choices.md`. Generated strategies are untrusted and MUST be SMT- or kernel-proven before entering the law set; any enabled capability MUST emit a validation certificate.

### 4.5 Performance model

Performance is a first-class correctness-adjacent obligation. Every emitted artifact MUST carry a manifest grade report with at least:

| Field | Type | Meaning |
|---|---|---|
| `cost_bound` | GradeExpr | worst-case instruction/comparison count |
| `stack_bound` | GradeExpr | max frame bytes |
| `footprint_bound` | GradeExpr | peak live memory |
| `energy_bound` | GradeExpr | estimated energy |
| `bandwidth_bound` | GradeExpr | bytes moved |
| `latency_bound` | GradeExpr | target cycles/time |
| `reliability_bound` | GradeExpr | retry/timeout/partial-failure budgets |
| `size_bound` | GradeExpr | generated code bytes |
| `zero_copy` | Bool | proven absence of intermediate I/O buffers |
| `safety_checks` | Nat | emitted hardware safety checks |
| `no_gc_rc` | Bool | MUST be true |

Per-domain optimization targets are inherited from `implementation.md` §§13–52 and MUST be encoded as grade instances (§2.6). The pass manager minimizes a weighted sum of grades, where weights are declared in the build file and content-hashed.



### 4.6 Purpose-built semantic backend

HILANG's primary release backend (`crates/hi-mir`, `crates/hi-encode`, `crates/hi-codegen`) is a custom Rust 2024 stack that
consumes CORE terms directly and exploits the language's semantic facts instead
of lowering to a generic compiler IR first. LLVM IR emission is a selectable output path
(`--backend=llvm`) whose input is the backend's optimized MIR, so the
optimization decisions are the backend's on both paths.

The backend pipeline is:

1. **Semantic fact extraction** — effect rows, grade bounds, refinement facts,
   linearity evidence, and compile-time constant results are copied from the
   checked CORE declaration into `backend.Facts`. If the decoded declaration
   lacks an effect row, it is reconstructed from CORE subterms and canonical
   evidence slots are assigned to closed rows.
2. **SSA construction** — CORE expressions are lowered to basic blocks with
   virtual registers, explicit control-flow edges, and typed terminators.
3. **Semantic optimization** — whole-module small-worker inlining, equality-saturation-style rewrites, dominator-based constant propagation, SSA CSE/GVN/PRE, algebraic identities, strength reduction, self tail-call elimination, dead-code elimination, refinement-informed check removal, and effect-directed cold-path block layout.
4. **Register allocation** — call-aware live-interval allocation at optimization levels 1–3 and PBQP reductions with R1/R2/RN rules at level 4, with callee-saved registers preferred for values live across calls, move coalescing, constant rematerialization, and spill slots when pressure exceeds the available registers.
5. **Instruction selection and encoding** — target-specific x86-64, AArch64, RISC-V64, eBPF, and Wasm encoders emit compact machine code or modules with relocated branches and aligned frames; block layout separates cold paths using effect rows.

Research basis: e-graphs/equality saturation (`egg`, egglog, DialEgg) supply the rewrite architecture; SSA and multi-level IR design follow MLIR/GlobalISel rationale; live-interval linear scan and PBQP reductions follow mainstream register allocators used by LLVM and Cranelift; algebraic-effect compilation research informs the use of effect rows as optimization and layout facts. The release implementation includes bounded typed equality saturation with cost-based extraction, persistent, versioned per-function e-graph/saturation/extraction queries, effect-aware GVN/PRE, fixed-point SSA optimization with natural-loop LICM and BDD-proven bounded superoptimization, call-aware linear scan, PBQP reductions, closed tail-resumptive and explicit multi-shot handler lowering, and the 48 semantic suites of `hitest --domains` (4 foundational, one per domain tool).

**Proper tail calls (normative).** A call in tail position MUST replace the
caller's activation on every target, at every optimization level and on both
backends, so any chain of tail calls — self or mutual, including through a
tail-resumptive handler operation — runs in bounded stack (choices.md C23).
Native code jumps after tearing the frame down (callee-pops stack arguments),
Wasm uses `return_call`, the LLVM path `musttail` (under `tailcc`, or a uniform
prototype on RISC-V), and eBPF jumps within one function.

Backend selection is explicit via `--backend=custom|llvm`. The default
is `custom`; release ELF artifacts are produced through the custom backend and
the existing deterministic ELF writer. `llvm` emits LLVM IR and, through `llc`/`ld.lld`, Linux
executables for x86-64, AArch64 and RISC-V. The custom backend emits x86-64, AArch64, RISC-V64, eBPF, and complete Wasm32/Wasm64 modules; it serves all ten target triples of §5.1.
---

## 5. Target ABIs and binary formats

### 5.1 Calling conventions

| Target | ABI | Notes |
|---|---|---|
| `x86_64-unknown-linux-gnu` | SysV AMD64 | static PIE, no loader; features from `--target-cpu` |
| `aarch64-unknown-linux-gnu` | AAPCS64 | static PIE, no loader; features from `--target-cpu` |
| `riscv64-unknown-linux-gnu` | RISC-V LP64 | static PIE, no loader; features from `--target-cpu` |
| `x86_64-unknown-none-elf` | custom freestanding | no interpreter, no dynamic section |
| `aarch64-unknown-none-elf` | custom freestanding | exception vectors from `handler interrupt<n>` |
| `riscv64-unknown-none-elf` | custom freestanding | SBI calls via `cap<SBI>` |
| `wasm32-wasi` | WebAssembly MVP + WASI | stack machine, 32-bit linear memory |
| `wasm32-wasi-threads` | WebAssembly + threads + WASI (wasi-threads) | shared linear memory imported from the host; `spawn` is a real thread (`thread-spawn`, `wasi_thread_start`) |
| `wasm64-wasi` | WebAssembly memory64 + WASI | 64-bit linear memory |
| `bpfel-unknown-none` | eBPF | r1–r5 arguments, r0 return |

Floating point: x86_64 XMM0–7, aarch64 V0–V7, riscv64 fa0–fa7. Float parameters and results use these registers in order, numbered independently of the integer argument registers; parameters beyond the registers of their class are passed on the stack in parameter order.

A target is a triple plus a CPU. `--target-cpu=SPEC` names the CPU, where `SPEC` is `native` or a level, optionally followed by `,+feature` / `,-feature` edits:

| Architecture | Levels (features) | Features |
|---|---|---|
| x86-64 | `x86-64` (none), `x86-64-v2` (popcnt), `x86-64-v3` (popcnt lzcnt bmi1 bmi2 avx2) | `popcnt` `lzcnt` `bmi1` `bmi2` `avx2` `ibt` `shstk` |
| aarch64 | `armv8-a` (none), `armv8.1-a` (lse), `armv8.9-a` (lse cssc) | `lse` `cssc` |
| riscv64 | `rv64gc` (none), `rva22u64` (zba zbb), `rva23u64` (zba zbb zicond) | `zba` `zbb` `zicond` |

`ibt` and `shstk` (CET; cpuinfo `ibt`, `user_shstk`) do not change the ISA level: with `ibt` every indirect-branch target starts with `endbr64` and the ELF GNU property claims IBT; with `shstk` it claims SHSTK. Without them nothing is claimed.

`native` is the default and resolves from the host's `/proc/cpuinfo` to the features above; it MUST be rejected when the triple's architecture or OS differs from the host's (cross and freestanding builds MUST name a CPU). Wasm and eBPF triples MUST reject `--target-cpu`: their instruction sets are fixed by the triple. The resolved feature list MUST be hashed into the compilation's query keys and recorded in the manifest. Instruction selection per feature is normative in `implementation.md` §5.1.

### 5.2 HILANG handler ABI

No register is reserved for a handler environment (choices.md C11): every register outside the encoders' scratch set is allocatable (scratch: x86_64 R10/R11; aarch64 X8, X16, X17 — X16/X17 are AAPCS64's intra-procedure scratch; riscv64 t0–t2; bpfel r4/r5). Wasm's funcref table holds only address-taken functions (choices.md C22).

Handlers are resolved at compile time (choices.md C17): `perform op(v)` runs the clause of the handler the evidence specialization selects, in place for a tail-resumptive clause, so no handler record and no handler environment exist at run time. A clause reached by yielding receives the continuation as a value (a defunctionalized closure); `resume k v` runs it under the re-installed handler.

### 5.3 Stack frame layout

```
[higher addresses]
  caller's frame
  return address
  saved callee registers
  handler environment pointer
  region token array
  local slots (aligned)
  spill area
[lower addresses] -> SP
```

Frame size MUST be a multiple of 16. Stack probes emitted when frame > 4096 bytes.

### 5.4 ELF64 layout

Headers: `ELF64_Ehdr` with `ET_EXEC` or `ET_DYN`, `e_machine` per target, deterministic `e_ident`.

Program headers: `PT_PHDR`, `PT_INTERP` (dynamic only), `PT_LOAD` (RX and RW), `PT_DYNAMIC` (dynamic only), `PT_GNU_STACK`, `PT_GNU_RELRO`, `PT_NOTE`.

Sections, in order: `.text`, `.text.*` (per-function COMDAT groups), `.rodata`, `.data`, `.bss`, `.got`, `.got.plt`, `.plt`, `.dynsym`, `.dynstr`, `.gnu.hash`, `.rela.dyn`, `.rela.plt`, `.symtab`, `.strtab`, `.shstrtab`, `.eh_frame`, `.eh_frame_hdr`, `.debug_info`, `.debug_abbrev`, `.debug_line`, `.debug_str`, `.comment`, `.note.hilang.manifest`.

Relocations: x86_64 `R_X86_64_RELATIVE`, `R_X86_64_IRELATIVE`, `R_X86_64_64`, `R_X86_64_PC32`; aarch64 `R_AARCH64_RELATIVE`, `R_AARCH64_ADR_PREL_PG_HI21`, `R_AARCH64_ADD_ABS_LO12_NC`; riscv64 `R_RISCV_RELATIVE`, `R_RISCV_CALL_PLT`, `R_RISCV_HI20`, `R_RISCV_LO12_I`. GOT-based symbol bindings and IFUNC for resolver functions are required where the ABI provides them.

Build-id: BLAKE2b-256 of the final manifest.

### 5.5 Freestanding

- No `PT_INTERP`, no `.dyn*`, no dynamic relocations.
- `_start`: set SP, clear `.bss`, copy `.data` LMA→VMA, call `hi_main`, invoke halt effect.
- Interrupt vectors declared via `handler h (caps…) : interrupt<n> where op fire => body`; vector table emitted in `.text.vectors` (choices.md C15). Vector n is the x86-64 IDT vector (0–255), the AArch64 exception table entry (0–15; 2 KiB aligned, 16 × 128 B, `VBAR_EL1`), or for RISC-V the vectored `stvec` entry (0: every exception; n: interrupt cause n). Generated stubs save and restore the caller-saved registers (and the exception return state) around the call of the handler, which is an ordinary function. The handler's parameters are capabilities only, and its body may only perform `sbi`. A vector without a handler halts with code 78. Freestanding x86-64 code uses no red zone.
- RISC-V SBI calls (`std::sbi`; the builtins `sbi_call`/`sbi_value`) are accepted only in a function holding a `cap<SBI>` parameter, which only the platform grants, to the entry or to an interrupt handler.

### 5.6 C foreign functions

On the hosted native targets a bodiless `@[extern("c")]` / `@[extern("c", "sym")]` function, whose row contains `ffi`, is a C function called by the platform C ABI of §5.1 (SysV AMD64, AAPCS64, RISC-V LP64D), linked statically from C objects and archives (`hic --link`); `variadic(n)` marks a variadic C function with n fixed parameters. `@[export("c", "sym")]` defines the C symbol `sym` for a HILANG function and `c_function f` is the C function pointer of the top-level function `f`. Parameter types map to C types exactly (`Int` int64_t, an `Int` refined to exactly the range of int8_t … uint32_t that type, `Bool` _Bool, `Float` double, `String` and `Array` pointers, a structure of scalars a struct by value, `A -> B` a callback with an environment); anything else is rejected at the declaration. A linked program starts in a startup object that installs thread-local storage, the stack-protector canary and the `.init_array` constructors. Freestanding targets have no C runtime and reject foreign functions. The decisions are recorded in `choices.md` C21; std::ffi provides C pointers and byte buffers C writes into.

---

## 6. Runtime model

The runtime is minimal and contains **no allocator GC, no reference counting, no write barriers, no finalizers, and no safepoints**.

| Symbol | Purpose |
|---|---|
| `hi_trap(code)` | defined trap (overflow, bounds, refinement failure) |
| `hi_region_open(base,size)` | region initialization |
| `hi_region_reset(r)` | bulk deterministic reclamation |
| `hi_handler_resume(k,v)` | continuation resume |
| `hi_atomic_cas` | atomic operation primitive |
| `hi_prof_enter/exit` | optional profiling |
| `hi_dbg_*` | debug support |

All runtime functions are implemented in HILANG itself or in a small verified assembly library. No hidden allocation, no background threads.

---

## 7. Toolchain

### 7.1 CLI commands

All 54 tools are dispatched by the unified Rust 2024 multicall binary `hilang` (`crates/hi-cli`, with symlinks installed into `dist/bin/`); all diagnostics MUST be emitted as JSON on stderr and human text on stdout.

| Command | Required flags | Exit codes |
|---|---|---|
| `hic` | `--target=<triple>` `--emit=asm\|obj\|elf\|llvm\|check` (`check`: front and middle end, no code generation; the output is the manifest) `--library` `--separate` `--opt=0..4` `--solver=z3\|cvc5\|both\|kernel` `--freestanding` `--image=bin\|hex` `--arena=<bytes>[K\|M\|G]` (freestanding: the arena size, choices.md C6) `--explain` `--llm-strategy` | 0 ok, 1 type error, 2 proof failure, 3 target error, 4 internal |
| `hibuild` | `--config=BUILD.hi` `--remote=<url>` | 0 ok, 1 plan error, 2 action failure, 3 cache error |
| `hils` | `--stdio` or `--port=<n>` | 0 clean exit |
| `hidap` | `--port=<n>` | 0 clean exit |
| `hitest` | `--suite=<path>` `--module-path=<dir>` `--cross=<triples>` | 0 pass, 1 fail |
| `hifmt` | `--check\|--write` | 0 ok, 1 diff |
| `hilint` | `--level=warn\|error` | 0 ok, 1 findings |
| `hidoc` | `--out=<dir>` | 0 ok |
| `hirepl` | `--target=<triple>` | 0 clean exit |
| `himanifest` | `verify\|show <artifact>` | 0 valid, 1 invalid |
| all other `hi*` binaries | tool-specific | 0 ok, 1 error |

`requires`/`ensures` contracts are discharged statically: every call proves its callee's `requires` and every body its own `ensures` (§2.3), so a contract never needs a run-time monitor and `hic` has no flag to emit one. `--explain` emits structured JSON explanations of inference and proof decisions and is part of the stable `hi-compiler` / `hi-cli` surface.

Diagnostic JSON schema:

```json
{
  "severity": "error|warning|info",
  "code": "E.TYPE.MULTIPLICITY",
  "span": {"file":"src/main.hi","line":3,"col":7,"lo":12,"hi":19},
  "message":"linear value used twice",
  "facts":[{"kind":"proof-state","value":"..."}],
  "fixes":[{"title":"insert consume","edits":[]}]
}
```

`file` is the source path as given to the tool (the content hash only for a module whose path is unknown), `line`/`col` are 1-based (columns count Unicode code points) and locate `lo`; `lo`/`hi` are the byte range. A diagnostic without a source location has an empty `file` and zero fields. Messages carry no location prefix. Exit codes are derived from diagnostic codes, never from message text.

`hic` writes its output only after a successful compilation (to a temporary file renamed into place), so a failed compilation leaves no output file. Several inputs compile to one output only when they form one program: every input but one is imported by another (resolved through `--module-path`); otherwise `hic` fails with `E.HIC.PROGRAMS`. A source inside a workspace — the nearest directory at or above it holding a `hi.pkg` manifest — also imports the workspace's modules (the workspace directory is searched after `--module-path`) and the packages its manifest requires, resolved offline from `hi.lock` and the packages `hibuild` vendored into the workspace's store directory (its manifest's `workspace(cache = …)`, default `.hicache`; `hibuild` keeps its CAS, action cache and provenance there and has no flag for it); an import of a package the manifest does not require is `E.PACKAGES`, and a package not yet vendored is an error telling the user to run `hibuild`.

`himanifest verify` extracts the CBOR manifest from the ELF note `.note.hilang.manifest` (or the Wasm custom section `hilang.manifest`), checks the build-id against the manifest digest, and re-checks every certificate independently of the compiler (`crates/hi-manifest`): the kernel replays the embedded elaborated CORE module, each pass certificate is re-derived from its proof, each backend validation certificate's claims are re-checked from the embedded payloads (each distinct payload is embedded once, in the validation section; the `backend_report` field lists the backend's validation records with their claims, which address the payloads, never the payload bytes again), and the certificate-chain digest and the sealed translation-validation certificate are recomputed. `--source <file>` additionally checks the source's content address.

### 7.2 LSP server

MUST support: `textDocument/didChange`, `publishDiagnostics`, `hover` (type, effect row, grade, proof state), `definition`, `references`, `inlayHint` (multiplicity/effect/grade), `semanticTokens` (proof/ghost tokens distinct), `codeAction` (synthesize proof, strengthen precondition), `documentSymbol`, `completion`.

Semantic answers come from the elaborated and kernel-checked CORE module, never from surface text:

- `hover` shows the inferred type of the term or binder under the cursor, the binder's multiplicity, and the effect row and grade the elaborator inferred; on a declaration, its elaborated signature with inferred row and grade; on the span of a proof obligation, its proof state (hypotheses, goal, status, solver, certificate).
- `definition` and `references` resolve names through the module's scopes and follow imports into the files the module loader read (module `a::b` is `a/b.hi` on the module path: the document's directory, the workspace root, then the configured directories; a module of a package the document's `hi.pkg` workspace requires is read from that package, as `hic` does). A fetched package's file exists only in the package store: its URI is `hipkg:///<package>/<path>?workspace=<dir>`, the server declares the `hipkg` scheme in `workspace.textDocumentContent` and serves its text by `workspace/textDocumentContent` (LSP 3.18), and an opened package document elaborates against the packages of its workspace.
- `inlayHint` shows the inferred type and multiplicity of `let` binders and the inferred effect row and grade of functions that declare none.
- `semanticTokens` marks multiplicity-0 binders and their uses as `ghost` and the text of tactic proofs and proof notes as `proof`.
- `publishDiagnostics` carries every syntax error of the multi-error parse, or the elaboration or kernel error, plus coverage warnings, open obligations and `//!` proof notes.
- Each change is parsed at once; elaboration runs once the document has been quiet for a debounce period (200 ms by default), and the result of a run that a later change superseded is discarded. Requests that need the elaborated module wait for the current version's analysis.

### 7.3 DAP adapter

MUST support: breakpoints, step in/out/over, stack trace, scoped variables, and virtual scopes for `Proof`, `EffectRow`, `Grade`, and `Region` values. Ghost variables MUST NOT affect program memory.

`hidap` debugs the compiled program, not a model of it:

- **Launch.** `program` is a HILANG source, which `hidap` compiles to an executable (`opt` selects the level; default hic's), or an ELF executable built by `hic`; `args` and `cwd` are the program's. The debug information names the compiled source by its base name, found as `program` or, for an executable, in `cwd` or next to it, whichever has the compiled content, and imports by their path under `modulePath`. When the host can run the target's code (an x86-64 Linux host and an `x86_64-unknown-linux-gnu` program), the program runs natively under ptrace. Otherwise (Wasm, another ISA, a freestanding image) it runs under the backend's reference interpreter, which stops only at source function calls: breakpoints bind to the entry of the enclosing function and stepping moves between calls. The launch response's `mode` (`native` or `interpreter`) and `reason` say which, and a console output event repeats it.
- **Breakpoints.** A line breakpoint is an `int3` at the first statement of the line (or of the next line with code) in every function and every inlined call (`DW_TAG_inlined_subroutine`) the DWARF line table places it in; a function breakpoint (`setFunctionBreakpoints`) is one at the function's entry and at the entry of every inlined call of it. The original byte is restored and the instruction single-stepped when the program resumes over it.
- **Stepping.** `next` single-steps to the first statement of another line, runs a call to its return address (in the calling frame, so recursion does not stop early) and stops in the caller when the function returns; `stepIn` also stops at the entry of a called function that has line information; `stepOut` runs to the return address in the caller's frame. Frames are identified by their canonical frame address from `.eh_frame`. An inlined call is a frame of its own within its caller's: `next` steps over its code like a call, leaving its code returns from it, `stepOut` runs until its code is left, and a stop at the entry of inlined calls shows them not entered yet (the caller at the call), each `stepIn` entering one without running code; a function breakpoint stops in the function it names.
- **Threads.** Every thread the program creates is traced; a stop stops all of them (all-stop), and a breakpoint another thread hit meanwhile is hit again when it resumes. `pause` stops a running program.
- **Stack and variables.** `stackTrace` unwinds with the `.eh_frame` call frame information (callee-saved registers restored per frame) and gives each frame's source position from the line table; the inlined calls containing a frame's code are frames inside it, each caller at the call's position. `Locals` are the DWARF parameters (of an inlined call, its abstract origin's, located by its concrete entries) read from the registers and stack slots their location lists name at the frame's pc (`<optimized out>` outside every range, `<unavailable>` for a register a caller frame cannot recover), formatted by their elaborated type, followed by the erased (multiplicity 0) parameters, which have no run-time value.
- **HILANG scopes.** `Proof` (contracts, and the proof obligations of the function's body with how each was discharged), `EffectRow`, `Grade` (the function's grade and the program's grade bounds) and `Region` (the lexical regions active at the stop) come from the elaborated CORE module and grades in the binary's `.note.hilang.manifest`; source positions are mapped only when the source file on disk still has the compiled content address.
- **Output and exit.** The program's stdout and stderr are forwarded as `output` events while it runs; `exited` carries its exit status (128 + n when signal n killed it), including the C2 trap codes.

### 7.4 Build tool

- Config language: Starlark (`starlark`, `crates/hi-build/src/starlark_eval.rs`).
- CAS blobs are content-addressed and relocatable: `hibuild` materializes the same store into a project-local directory, shared daemon store, or remote mount without changing action hashes. REAPI workers for x86_64/aarch64/riscv64 are interchangeable action executors. Frontend (Starlark) and backend (executor) remain separate processes.
- Action key: BLAKE2b-256 of canonical CBOR of `{inputs, outputs, tools, env, platform, flags}`.
- CAS: BLAKE2b-256 addressed blobs, zstd compressed.
- Remote: Bazel Remote API v2 gRPC (`tonic`/`prost` in `crates/hi-build/src/reapi.rs`) + HTTP(S) CAS and package archive fetching (`ureq` + `rustls` in `crates/hi-build/src/remote.rs`), with SHA-256 wire digests (choices.md C7).
- Sandbox: Linux namespaces + seccomp (`nix` in `crates/hi-build/src/sandbox.rs`); no network; read-only toolchain.
- Persistent workers: one `hic --worker` per (tool hash, platform).
- Packages: a `hi.pkg` manifest (`package(name, version)`, `require(name, version, path | git + commit | url + sha256)`, and in a workspace's manifest `workspace(cache)`, its store directory) per package and workspace; minimal version selection; fetched trees vendored into the CAS by tree digest; module `p::…` belongs to package `p` and is importable where `p` is required (implementation.md §6.2).
- Lockfile: `hi.lock` with every package version read (source, tree digest, selection), source hashes, tool hashes, solver versions, target triples.
- Provenance: SLSA v1.1 attestation in `.note.hilang.manifest`.
- `hibuild` (`crates/hi-build`): BUILD files are Starlark; `load("@std//rules:hi.bzl", ...)` resolves to an embedded prelude defining `hi_library`, `hi_binary` and `hi_test`, `load("@p//dir:file.bzl", ...)` to a file of required package `p`, and `action(name, srcs, outs, cmd, env)` declares a sandboxed command. HILANG rules run on a persistent `hic --worker` per (hic digest, platform), started inside the sandbox and sent every source and importable module in its requests. The platform in each key is the target triple with the resolved CPU features. Outputs are materialized from the CAS by digest, so a workspace at another path gets the same keys and hits. `--remote` is a cache: REAPI v2 (`grpc://`) or the bazel-remote HTTP(S) protocol (`http://`/`https://`, `/ac/` + `/cas/` via `ureq` + `rustls`). `--remote-exec` (repeatable) sends actions to REAPI v2 Execution endpoints in turn: interchangeable workers. HILANG rules there run `hic --request`, the worker protocol as one command, with the executor's own hic. The executor must have the same hic digest, which a platform property pins. `hibuild serve --listen ADDR --root DIR` is such an endpoint: Capabilities, CAS, ByteStream, ActionCache and Execution, running actions in the Linux sandbox. Digests are BLAKE2b-256, carried as described in choices.md C7. Every binary embeds its action's provenance (build definition and builder, independent of the executor) under the manifest key `provenance`, and `himanifest verify` checks it. The Linux sandbox is a pivot_root into a directory holding only the declared inputs, with read-only `/usr` and devices, a private `/tmp`, an empty environment except the hashed variables, `no_new_privs` and a seccomp filter failing `socket(2)` for every family but `AF_UNIX` (amd64, arm64). Each provenance statement records what was enforced. A cache hit records only that this build observed no execution. Solvers in provenance are those the compilations reported using. `hi_library` `size` budgets bound the executable-section bytes of dependent binaries; other budget values are recorded in the library interface, not checked.
- Release bundle (`hibuild release`, `crates/hi-build/src/release.rs`): the host `hilang` multicall binary and 54 tool symlinks, the standard library sources with `std-manifest.json`, strictly verified x86-64 freestanding images (`.elf`, `.bin`, `.hex`), a reproducibility report, a CycloneDX 1.5 SBOM, a SLSA v1.1 provenance attestation over every artifact, and `SHA256SUMS`/`BLAKE2BSUMS`.

### 7.5 Complete tool inventory

Core tools (10): `hic`, `hibuild`, `hitest`, `hils`, `hidap`, `hifmt`, `hilint`, `hidoc`, `hirepl`, `himanifest`. Self-hosting (`hiboot` / `hi1`) is intentionally excluded from scope (§10).

Specialized domain tools (44; all MUST exist and satisfy the CLI contract in §7.1):

| Tool | Responsibility |
|---|---|
| `hicomponent`, `higrad`, `hisem`, `hizk`, `hisync`, `himon` | component model, AD, formalization, zk certificates, structured concurrency, monitors |
| `hiprov`, `himodel`, `hisecure`, `hinet` | formal artifacts, model checking, secure compilation, neural-network certification |
| `hipim`, `hicert` | near-data placement, certification bundles |
| `hiagent`, `hirepo`, `hideploy` | agent control, proof-aware repo graph, QoS placement |
| `hiproof`, `himath`, `hifed`, `hiftqc` | proof search, formal libraries, federated learning, distributed quantum |
| `hionline`, `hilineage`, `hicodec`, `hipersistent` | online algorithms, provenance, codecs, persistent structures |
| `hitee`, `hishader`, `hiquant`, `hiparallel` | TEEs, shaders, quantization, DNN parallelism |
| `hiwasmfx`, `hirt`, `hirate`, `hiprob` | stack switching, real-time contracts, stream rates, probabilistic semantics |
| `hicgra`, `hineuro`, `hiams`, `hidqc` | CGRA mapping, neuromorphic mapping, AMS/hybrid, distributed quantum |
| `hiproto`, `hifair`, `hiagentsec`, `hitx` | protocol verification, fairness, agent security, transactions |
| `hisynth`, `hishift`, `hidistributed`, `hiparse`, `hihls` | verified synthesis, distribution shift, distributed verification, parsers, HLS |

Total: **54 CLI tools** (10 core tools + 44 specialized domain tools), all dispatched via the unified multicall `hilang` binary (`crates/hi-cli`) and symlinks installed in `dist/bin/` via `hilang install-links dist/bin` (`make build`). The authoritative list is `CORE_TOOL_NAMES` and `DOMAIN_TOOL_NAMES` in `crates/hi-cli/src/lib.rs` (and `CLI_TOOL_NAMES` in `crates/hi-build/src/release.rs`); this table is an index.


---

## 8. Verification and validation

### 8.1 Kernel (TCB isolation)

The kernel (`crates/hi-kernel`) is the only trusted component. It MUST implement:

1. Type checking of CORE declarations (`crates/hi-kernel/src/typecheck.rs`).
2. Proof-term and certificate replay checking (`crates/hi-kernel/src/proofcheck.rs`, `cert_replay.rs`; §2.5).
3. Linearity, uniqueness, and capability checking (`crates/hi-kernel/src/qtt.rs`).
4. Effect-row and grade well-formedness (`crates/hi-kernel/src/effects.rs`, `resources.rs`).
5. Inductive-family positivity, session-protocol, and termination-metric validation (`crates/hi-kernel/src/data_term.rs`).

**Cargo crate dependency isolation.** The Trusted Computing Base is isolated strictly by the **Cargo crate dependency boundary** of `hi-kernel` (`crates/hi-kernel/Cargo.toml`). `hi-kernel` MUST have **zero direct or transitive dependencies** on any untrusted compiler or solver crate — including `hi-core`, `hi-solver`, `hi-presburger`, `hi-bv`, `hi-syntax`, `hi-mir`, `hi-encode`, `hi-codegen`, `hi-domains`, `hi-compiler`, and `hi-build` — and MUST contain **zero `std::process::Command` / `std::process` or external solver invocations** across `crates/hi-kernel/src/` and every transitively reachable workspace crate (`hi-base`, `hi-hash`).

**No artificial LOC cap.** There is **no artificial LOC cap** on `hi-kernel`. Measured production line-of-code counts are collected and reported strictly as informational telemetry in the conformance audit and NEVER fail or downgrade conformance. TCB soundness is enforced structurally by Cargo's crate graph, `Cargo.lock`, and source-level audits rather than by an arbitrary line count.

**Trusted boundary.** Admission's verdict rests on checking alone (de Bruijn's criterion). What a search finds is recorded in the module as a certificate that admission (`hi_kernel::check` / `hi_kernel::check_and_decode`) checks, so a bug in a search can make the compiler reject a program but never make the kernel admit an invalid one:

- Termination: the certificate is each recursive function's measure, its `decreases` metric — written in the source, or found by the measure search (`crates/hi-core/src/termsearch.rs`) and recorded by the elaborator. The kernel checks the measure (`crates/hi-kernel/src/data_term.rs`) and rejects a recursive function that records none; the pass driver records the measures of the functions a pass creates (certification, below).
- Proof steps: a rewrite with a law, by a builtin's axioms or by unfolding a definition names the application it rewrites, and an unfolding also names the calls whose definitions its matches evaluate to select an arm. Choosing them (the first instance in the goal, smart unfolding, which calls evaluate) is the tactic's search (`crates/hi-core/src/tactics.rs`); the kernel checks the named step (`crates/hi-kernel/src/proofcheck.rs`), splits the goal over all the cases of the definition or axioms, and simplifies the result.
- Arithmetic: the decision procedures (`crates/hi-presburger`, `crates/hi-bv`) produce certificates that the kernel replays (`crates/hi-kernel/src/cert_replay.rs`; §8.2). Every arithmetic question admission asks — a verification condition, a comparison the simplification after a rewrite decides, the argument conditions of a law, the premises of a `have`, a decrease goal without a recorded proof, a resource bound's side conditions, an absurd dependent case, a representation hint's bounds — is settled by an obligation the module records, proving the question's goal under hypotheses among the question's; a question no obligation settles is answered no where checking decides it, and fails where checking requires it. Certification (`crates/hi-core/src/certify.rs`) runs admission's checks with search, recording a certificate for each question it proves and a measure for each recursive function without one, until a run records nothing new; elaboration certifies the module it produces and the pass driver every module a pass rewrites. A module missing a certificate or a measure is rejected.

**Audit.** TCB isolation is verified programmatically by `measure_kernel_tcb` (`crates/hi-verify/src/tcb.rs`), which inspects:
1. Direct dependencies in `crates/hi-kernel/Cargo.toml`.
2. The full transitive workspace `Cargo.toml` dependency closure starting from `hi-kernel`.
3. The full transitive `Cargo.lock` dependency closure (workspace and external crates).
4. Comment- and string-stripped Rust source scans across `crates/hi-kernel/src/` and every transitively reachable workspace crate (`hi-base`, `hi-hash`) for any forbidden crate identifier or `std::process` reference.

The conformance audit (`SEC-8.1`) enforces zero forbidden dependencies/references and reports kernel LOC counts as informational telemetry only.

### 8.2 Solver integration

- In-process certificate-producing decision procedures (exact Fourier–Motzkin with Farkas certificates over ℚ and Omega test in `crates/hi-presburger`, BDDs and ring normal form in `crates/hi-bv`) are the trusted certificate-producing path replayed by `hi-kernel` (`docs/spec/choices.md` C4).
- External Z3 and cvc5 solvers are invoked out-of-process over SMT-LIB2 (`crates/hi-solver/src/process.rs`, zero native FFI bindings) with deterministic 5s per-obligation timeouts when installed.
- With `--solver=both`, both run; any disagreement with each other or with the in-process decision is a hard error, and `--strict` fails if external solvers are requested but unavailable.
- Every in-process certificate is rechecked independently by the kernel.

### 8.3 Translation validation

Every pass emitting IR MUST produce a `ReflCert` whose claims justify its change under the function's facts. Each claim's proof payload is re-checked by the checker of its relation (for the backend's stages and machine code, value-graph proofs in `crates/hi-vg`); a change no claim proves is recorded `unverified`, which `--strict` rejects.

A `ReflCert` (`crates/hi-cert`) is a canonical-CBOR record of a version, the function, the pass, the before and after IR digests, the precondition digest, its claims and its solver certificates. Each `Claim` names a relation, the before and after digests it relates, the solver, and the content address of its proof payload. `himanifest verify` re-checks every claim from the payloads the artifact embeds and recomputes the hash chain.

### 8.4 Test suites

| Suite | Content |
|---|---|
| `unit` | parser, elaborator, kernel, IR passes |
| `golden` | source→IR→binary snapshots with hashes |
| `execution` | native x86_64 ELF; aarch64/riscv64 under qemu-user and freestanding images under qemu-system where installed; x86-64 freestanding images in the built-in emulator (`crates/hi-emu/src/x86emu.rs`) with UART/IDT/exit device models; Wasm under node; eBPF in the built-in verifier and VM (`crates/hi-emu/src/bpf_verify.rs`, `bpf.rs`) |
| `differential` | custom semantic backend vs LLVM path; native code vs the reference interpreter on unoptimized MIR |
| `property` | QuickCheck-style generators from refinements |
| `metamorphic` | relations from §25.3 |
| `fuzz` | structured parser/IR/ELF fuzzing |
| `repro` | byte-identical rebuilds with varying thread counts |
| `kernel` | accepted/rejected CORE and proof-term corpus |
| `semantic` | reproducible counterexample models for refinements, effects, grades, linearity, sessions, termination, flow |
| `optimizer` | wrong rewrite rejected by validator |
| `backend` | byte-level ELF headers, relocations, and freestanding images |
| `endtoend` | all target triples differential execution plus manifest validation |

### 8.5 Reproducibility gate

Two builds from identical inputs and different parallelism MUST produce byte-identical ELF files. All map iterations MUST be hash-sorted before emission. `hic --repro` (`crates/hi-compiler/src/compiler.rs` `repro_check`, `crates/hi-verify/src/repro.rs`) enforces this during compilation by rebuilding on dedicated Rayon thread pools with 1 thread and 4 threads and comparing artifact hashes.

### 8.6 Domain-by-domain correctness and performance obligations

Each row MUST have a dedicated test suite and a manifest grade report. `implementation.md` section numbers are normative for the transformation text.

| § | Domain | Correctness obligation | Performance obligation / test |
|---|---|---|---|
| 13 | Max performance / memory / layout | dependence proof, deterministic drop | `cost_bound`, `footprint_bound` |
| 14 | Cross-language synthesis | law reuse, no duplicate mechanisms | shared law-set validation |
| 15 | Further concepts / stack-wide | proof-carrying kernel, AARA | grade suite |
| 16 | Formal foundations / resource analysis | kernel recheck, NbE, AARA, Ix caveat | proof budget, `cost_bound` |
| 17 | Verifiable computation / domain-specific | STOKE/Souper equivalence, session proofs | grade-weighted extraction |
| 18 | Reactive / numerical / speculation | constant-time, FP rounding, CEGIS | `SafetyChecks`, repro suite |
| 19 | Locality / shape / temporal / assurance | PIM transfer, CRDT laws, shields | `Bandwidth`, `Storage` |
| 20 | Supply chain / targets / HLS-lite | SLSA provenance, TAL chain, no GC | repro suite, `Latency` |
| 21 | Structured concurrency / CFI / tables | deadlock-freedom, CFI theorem, schema proofs | `Stack`, table benchmarks |
| 22 | Secure compilation / formats / drivers | full abstraction, EverParse inverse, driver protocol | `SafetyChecks` |
| 23 | Backend / causal / neural | PBQP legality, do-calculus, NN robustness | `Cost`, `Energy` |
| 24 | Sealed world / bootstrap / DSU | closed-world proof, seed ladder, interface refinement | repro + execution |
| 25 | Data-centric / dataflow / sparse | transfer accounting, progress, relation validity | `Bandwidth`, metamorphic |
| 26 | Tiered memory / qualification / debug | tier proof, cert bundle, DWARF fidelity | `Latency`, repro |
| 27 | Agent-oriented / typed LLM | BDI plan proof, schema-checked output | `TokenCost`, `kvcache` |
| 28 | In-network / mechanisms / repos | P4 whole-switch proof, IC, provenance-safe reuse | `Bandwidth`, `Gas` |
| 29 | Normative institutions / edge | deontic consistency, QoS placement proof | `Latency`, `Energy` |
| 30 | Bitememporal / energy scheduling / reclamation | shifted-risk, temporal keys, no GC/RC | `Energy`, `Footprint` |
| 31 | Proof search / formal artifacts | kernel admission, taint tracking | proof budget, rebuild reuse |
| 32 | Federated / FTQC | SecAgg/DP, QEC distance, decoder feedback | `EPRCost`, `privacy` |
| 33 | Online / storage / provenance | competitive ratio, repair plan, forgery prevention | `Cost`, `Storage` grades |
| 34 | Codec / persistence | codec laws, version immutability | `Compressed`, `Footprint` |
| 35 | TEE / shader | attestation binding, uniformity, geometry | `SafetyChecks`, `warp_div` |
| 36 | Quantization / DNN parallel | error bound, bubble bound | `Quantized`, `Latency` |
| 37 | WasmFX / handlers down | typed continuations, linear resume | `Stack`, feature subset |
| 38 | Mixed-criticality / stream rates | deadline, buffer bound, backpressure | `Stack`, `Buffer` |
| 39 | Probabilistic compilation | s-finite kernel, ADEV, inference backend | `Privacy`, `Cost` |
| 40 | CGRA | graph-minor legality, II selection | `II`, `Latency` |
| 41 | Neuromorphic | crossbar fit, spike routing | `Energy`, `Area` |
| 42 | AMS / hybrid | ODE refinement, clock domains, reachability | `Energy`, `Area` |
| 43 | DQC / quantum networks | teleport correctness, BellKAT laws | `EPRCost` |
| 44 | Protocol verification | symbolic/computational soundness, FS/PCS | solver budget |
| 45 | Fairness / explainability | relational parity, sufficient conditions | `Fairness` grade |
| 46 | Agent control / injection | capability scope, target admission | injection suite |
| 47 | Transactions / isolation | serializability, isolation level | `Isolation`, `Cost` |
| 48 | Synthesis | type/example soundness, kernel admission | `Synthesis` budget |
| 49 | Distribution shift | shifted-risk certificate | `Shift` grade |
| 50 | Distributed verification | state-machine safety, VST transfer | execution + repro |
| 51 | Verified parsers | grammar equivalence, round trip | parser suite |
| 52 | Verified HLS | source→RTL correctness, SAT validation | `Timing`, `Area` |



---

## 9. Implementation architecture (Rust 2024)

### 9.1 Workspace layout (23 Cargo crates)

HILANG is implemented as a **Rust 2024 edition 23-crate Cargo workspace** (`Cargo.toml`, `resolver = "3"`) with Rayon wave-parallel compilation, the `hi-query` content-addressed incremental spine, the `hi-vg` value-graph translation validator, and `ureq` + `rustls` HTTPS transport in `hi-build`:

```text
Cargo.toml               Rust 2024 edition 23-crate workspace manifest (resolver = "3")
Makefile                 Build, check, clippy, generate-check, test, conformance, release targets
crates/
  hi-base/               shared compiler foundation: lasso string interning, 4-byte IndexVec IDs, foldhash/hashbrown SwissTables, IrKind/Span/Mult/GradeOp/Module, JSON diagnostics
  hi-hash/               BLAKE2b-256 content addressing (blake2b_simd), SHA-256 (sha2), RFC 8949 canonical CBOR codec
  hi-presburger/         in-process exact Fourier–Motzkin (Farkas over ℚ) and Omega-test integer prover (dashu-int)
  hi-bv/                 commutative-ring normal form, abstraction pass, and BDD bit-vector equivalence prover
  hi-solver/             out-of-process Z3/cvc5 SMT-LIB2 client with deterministic timeouts
  hi-syntax/             UTF-8/NFC normalization, lexer, layout-aware Pratt parser, CST, canonical codec, hygienic macros, formatter (hifmt)
  hi-kernel/             strictly isolated TCB: CORE AST, CBOR codec, NbE, type/proof/QTT/effect/resource/session/termination checking, certificate replay (zero deps on untrusted crates or std::process)
  hi-vg/                 gated-SSA value-graph translation validator (bisimulation, allocation erasure, gamma/choice/loop rules)
  hi-query/              content-addressed memoized query engine with single-flight deduplication, cycle detection, and zstd CAS
  hi-cert/               digest-bound proof, translation-validation (ReflCert), and tensor-algebra certificates
  hi-core/               bidirectional elaborator, Miller unification, module loader, embedded stdlib (89 modules), attribute registry, tactics, measure search, certification, comptime, defunctionalization, evidence passing, CORE mid-end, proof erasure
  hi-mir/                Rayon wave-parallel native semantic SSA/LIR backend: CPU features, CORE→MIR lowering, persistent query spine, cfg-egraph, SCCP, ranges, aegraph, vectorization, MemSSA/SROA, optimal inlining, BDD superopt, tensor e-graph, IRC & PBQP regalloc with Rideau–Leroy validation, reference lowering, compiled MIR/LIR interpreter
  hi-manifest/           manifest schema, ELF/Wasm extraction, SLSA v1.1 provenance, no-GC/no-RC enforcement, independent certificate-chain verifier
  hi-encode/             Rayon-parallel ISA encoders (x86-64, AArch64, RISC-V 64, Wasm32/Wasm64/wasi-threads, eBPF), independent decoders (iced-x86, disarm64, riscv-decode, wasmparser, RFC 9669 eBPF), machine-code & LLVM object lifters, DWARF 5 location/inline/CFI builders, symbolic disassembly
  hi-codegen/            target specs, ELF64 object & GNU property writer, mold-style deterministic static ELF64 linker, C startup (crt), DWARF 5, .eh_frame, freestanding runtime & bin/hex firmware images, eBPF BTF/BTF.ext, Wasm manifest, textual LLVM IR emitter
  hi-domains/            529-pass catalog (passes.json, spec.rs), topological dependency registry, Rayon-parallel mid-end pipeline, DomainView/DFG, SAT solver, 53 domain tables, 44 --emit domain artifact emitters
  hi-emu/                freestanding x86-64 emulator (iced-x86), BTF/BTF.ext validator, RFC 9669 eBPF static/path-sensitive verifier (Tnum + intervals) & VM
  hi-build/              hibuild: Starlark planner (starlark), action graph, CAS, hi.pkg MVS/vendoring/hi.lock, Linux namespace+seccomp sandbox (nix), persistent workers, REAPI v2 gRPC (tonic/prost/tokio), HTTPS CAS/archive transport (ureq + rustls), release bundler
  hi-compiler/           compilation driver, pass orchestration, separate compilation, Z3/cvc5 cross-checking, CORE linter (hilint), doc generator (hidoc), incremental REPL (hirepl)
  hi-lsp/                LSP 3.18 language server (hils) over stdio/TCP (lsp-server, lsp-types)
  hi-dap/                DAP debug adapter (hidap): native ptrace (nix) + DWARF 5 / .eh_frame (gimli/object) + interpreter fallback + manifest scopes
  hi-verify/             hitest runner (16 modes + 48 semantic domain suites), conformance audit, strict Cargo/Cargo.lock/source TCB isolation audit
  hi-cli/                unified multicall `hilang` binary (mimalloc global allocator) dispatching all 54 CLI tools (10 core + 44 domain) via argv[0] symlinks in dist/bin/
std/                     89 embedded HILANG standard library modules (*.hi)
benchmarks/              matched HILANG, C, and Rust benchmark kernels
testdata/                corpora, cross-target programs, fuzz seeds
```

### 9.2 Pinned workspace dependencies (`Cargo.toml`)

All crates build via Cargo (`cargo build --release --bin hilang` / `make build`, verified with `cargo clippy --workspace --all-targets -- -D warnings` and `make test`):

| Purpose | Crate(s) | Notes |
|---|---|---|
| Core data structures & parallelism | `rayon`, `dashmap`, `hashbrown`, `foldhash`, `index_vec`, `lasso`, `smallvec`, `fixedbitset`, `bitflags`, `parking_lot`, `mimalloc` | Rayon wave-parallel compilation, compact niche-optimized IDs, concurrent interning, fast global allocator |
| Hashing, serialization & compression | `blake2b_simd`, `sha2`, `hex`, `serde`, `serde_json`, `zstd` | BLAKE2b-256 CAS keys, SHA-256 REAPI wire digests, zstd blob compression |
| Exact integers & Unicode | `dashu-int`, `unicode-normalization` | Arbitrary-precision Presburger arithmetic, UTF-8 NFC normalization |
| Binary formats, ISA decoders & DWARF | `iced-x86`, `disarm64`, `riscv-decode`, `wasm-encoder`, `wasmparser`, `object`, `gimli` | Independent machine-code decoding/validation, Wasm emission/validation, ELF/DWARF 5 inspection |
| Build system, REAPI & HTTPS | `starlark`, `tonic`, `prost`, `tokio`, `ureq` (`rustls`), `nix`, `flate2` | Starlark `BUILD.hi`/`hi.pkg` evaluator, REAPI v2 gRPC, rustls HTTPS CAS/package transport, Linux namespaces/seccomp/ptrace |
| Editor protocols & stdlib | `lsp-server`, `lsp-types`, `include_dir`, `thiserror` | LSP 3.18 server, embedded 89-module stdlib, typed errors |
| Testing | `proptest` | Property-based soundness testing (`hi-bv`, etc.) |

External tools (`z3`, `cvc5`, `llc`/`ld.lld`) are invoked as subprocesses rather than linked via native FFI bindings.

### 9.3 Conventions

- All hashes are BLAKE2b-256; all canonical serialization is RFC 8949 deterministic CBOR with sorted map keys.
- Compiler hot paths use `mimalloc`, `lasso` symbol interning, compact 4-byte `IndexVec` handles, and `SmallVec` to minimize allocation overhead.
- Parallelism uses Rayon wave-parallelism over independent SCCs, functions, and read-only passes; no hash-map iteration order ever affects observable output (keys are sorted deterministically before hashing or emitting).
- Every exported API change updates all callers in the same change.
- No TODO/FIXME/stub in merged code; incomplete features are not merged.

---

## 10. Phased delivery and acceptance

| Phase | Deliverable | Acceptance test |
|---|---|---|
| 0 | Repo skeleton, hash/CAS/query engine, lexer, Pratt parser, CST, `hifmt` | golden parser corpus passes; two builds hash-identical |
| 1 | CORE AST, universes, kernel, elaboration, unification | kernel accepts/rejects term corpus correctly |
| 2 | Refinement logic, Z3+cvc5, certificates, proof budgets | obligations solved by both solvers with matching models |
| 3 | QTT multiplicities, linearity, ownership, region/borrow | move/leak/double-use diagnostics golden-tested |
| 4 | Effect rows, handlers, evidence translation, answer refinement | handler suite compiles; inference golden-tested |
| 5 | Grades, cost/stack/allocation inference, WCET | grade solver matches hand bounds |
| 6 | Sessions, capabilities, revoke, flow, constant-time, `contract<Spec>` effects, law checker | protocol/security/contract corpus passes |
| 7 | MIR, monomorphization, specialization, proof rewrites, BCE | optimizer validation certificates pass |
| 8 | E-graph, persistent/versioned saturation, CFG equality, superoptimizer, §4.4 passes | each pass has A/B evidence and validation |
| 9 | Direct ELF emitter, linker, DWARF | bootloader-free Linux ELF runs on x86_64 |
| 10 | LLVM path, lld, cross targets | differential execution on all Linux targets |
| 11 | Freestanding startup, devices, vectors, images | firmware tests pass on all three ISAs |
| 12 | `hibuild`, relocatable CAS/REAPI, interchangeable workers, sandbox, lockfiles | hermetic distributed build with remote cache hits |
| 13 | `hils`, `hidap`, `hitest`, `hidoc`, `hirepl`, `himanifest` | editor shows proof state and ghost variables end-to-end |
| 14 | Full verification/performance gates, reliability grades in manifest (self-hosting excluded by scope) | release manifests validate; conformance audit passes |

**Self-hosting scope exclusion.** Self-hosting (`hiboot` / `hi1` / `SEC-10-SELFHOST`) is **intentionally excluded from scope**. The Rust 2024 23-crate workspace is the canonical compiler implementation; the conformance audit records `SEC-10-SELFHOST` as `excluded_by_scope` (`crates/hi-verify/src/conformance.rs`).

### 10.1 HI0 definition

`HI0` = integers, booleans, `let`, `if`, `fn`, `exn<String>`, linear values, Z3 refinements, x86_64 ELF, direct emitter. It MUST run:

```hilang
total fn fact (n : Nat) : {v : Nat | v ≥ 1} ! {exn<String>} =
  if n = 0 then throw "zero" else n * fact (n - 1)
```

---

## 11. Open choices registry

The agent MUST record every choice in `choices.md`. Constraints:

| Choice | Constraint | Recommended default |
|---|---|---|
| Exact keyword spellings | Must match §1.1 | as listed |
| IR field names | Must match §4.2 | as listed |
| Reserved handler registers | Must not conflict with target ABI | as listed |
| Solver timeouts | Must be deterministic and hashed | 5s per obligation |
| Default effect row for `=>` | Must be nonempty | `{io, state<World> \| ρ}` |
| Region growth policy | Deterministic, no GC | bump allocation, page-size chunks |
| Linker script format | Deterministic, hash-stable | custom S-expression |
| Canonical CBOR variant | Deterministic map key order | RFC 8949 deterministic encoding |
| Tactic names | Kernel-checked only | `omega`, `simp`, `induction`, `refl` |

Any choice violating a stated invariant is non-conformant.

---

## 12. Appendices

### 12.1 Example module

```hilang
module example::search where

effect Counter { get : Nat; inc : () -> () }
effect NotFound { miss : () -> a }

data Vect (n : Nat) (a : Type) where
  Nil : Vect 0 a
  Cons : a -> 1 Vect n a -> Vect (n+1) a

total fn find (xs : 1 Vect n Int) (key : ω Int)
    : (Nat + Nat) ! {state<Counter>, exn<Nat>}
  decreases n
  = match xs with
    | Nil => throw 0
    | Cons y ys =>
        let c ← get
        inc ()
        if y ≡ key then pure (inl 0)
        else match find ys key with
          | inl i => pure (inl (i + 1))
          | inr e => throw (e + 1)
```

### 12.2 Build file

```python
load("@std//rules:hi.bzl", "hi_binary", "hi_library")

hi_library(
    name = "search",
    srcs = ["search.hi"],
    solver = "both",
    budgets = {"cost": "declared", "stack": "declared", "size": "64KiB"},
)

hi_binary(
    name = "tool",
    deps = [":search"],
    target = "x86_64-unknown-linux-gnu",
    opt = 4,
)
```

### 12.3 CLI transcript

```text
$ hic --target x86_64-unknown-linux-gnu --emit=elf --opt=4 --solver=kernel -o tool testdata/search.hi
hic: compiled 1 file(s)
  testdata/search.hi -> elf (6 obligations)
  passes: 26 transformed, 51 checked, 15 domain, 437 declined, 0 unverified
```

### 12.4 Definition of fully implemented

HILANG is fully implemented when:

1. All 529 named passes (20 frontend + 509 mid-end/post-link) are implemented and produce checked validation certificates; until then the manifest records each unimplemented pass as declined.
2. All ten target triples of §5.1 produce runnable binaries.
3. Every acceptance test in §10 passes.
4. `himanifest verify` succeeds on every released binary.
5. No emitted binary contains GC, RC, write barriers, finalizers, or safepoints.
6. Two byte-identical rebuilds reproduce identical hashes.
7. All 54 CLI tools (10 core tools + 44 specialized domain tools, dispatched via the multicall `hilang` binary; `hiboot` excluded by scope) exist and satisfy the CLI contract in §7.1.
8. All 15 delivery phases (§10, phases 0–14, with self-hosting excluded by scope) pass their gates.
9. All 15 axioms (§0.5) are enforced; no legacy or compatibility path exists.
10. Every adopted research result incorporated by §0.6 is realized in §2.6–2.11 or §8.6.

## Appendix A — Pass catalog incorporation

The authoritative pass list is the union of (a) `docs/spec/implementation.md` §4.3 rows of the form `| F<n> | \`name\` | … |` and (b) rows in §4.4 and §§13–52 whose first column is a backtick-quoted pass name. The compiler MUST:

1. Parse those tables into canonical JSON sorted by name (`crates/hi-domains/src/spec.rs`), matching `crates/hi-domains/src/passes.json` (embedded by `hi-domains`) and `docs/reference/pass-classification.md` (`hi_domains::classification_md`); `make generate-check` (`cargo test -p hi-domains --release -- spec_matches_implementation_md_byte_for_byte inventory_mechanism_class_and_emitter_counts` and `cargo test -p hi-verify --release --test integration pass_catalog_sync_with_docs`) verifies both are byte-for-byte in sync.
2. Verify the count: 20 frontend passes + 509 mid-end/post-link passes = **529** total.
3. Implement each pass according to its relation (§4.3) and the transformation text in `docs/spec/implementation.md`; a pass without an implementation is declined with that reason, never reported as run.
4. Attach a checked validation certificate to every pass result that transformed, checked or analysed the module.
5. Record declines and unverified results with reasons in the manifest.

No pass may be skipped, renamed, or merged without updating both documents and all callers.

## Appendix B — Standard library baseline

The stdlib MUST provide, each with proofs where applicable:

* Prelude: `Nat`, `Int`, `Fin`, `Bool`, `Option`, `Result`, equality, order, arithmetic laws.
* Containers: `Vect`, `List`, `Array`, `Stream`, `SparseTensor`, `Persistent`, `Bitemporal`, `Compressed`, `Quantized`.
* Effects: `State`, `Exn`, `Io`, `Counter`, `Trace`, `Atom`, `Contract`, `AgentAction`.
* Protocols: `Session`, `Consensus`, `Transaction`, `Temporal`, `LTL`, `Provenance`.
* Math: algebra, order, category laws, measures, probability, distances, grades.
* Verification: tactics, SMT wrappers, certificate builders, e-graph rules.
* Platforms: target intrinsics for x86_64/aarch64/riscv64/Wasm/eBPF/GPU/quantum/analog.

Every stdlib declaration MUST be content-addressed and ship its proof certificate.

The library is HILANG source (the directory `std/`, embedded in the compiler): module `std::name` is `std/name.hi`, elaborated and admitted by the kernel like any other module, and `import std::name` loads it whatever the module path. Its modules:

| Module | Contents |
|---|---|
| `std::prelude` | opens `bool nat int option result eq ord list fin vect io float` |
| `std::bool`, `std::nat`, `std::int` | connectives; `pred monus minNat maxNat isEven`; `abs signum minInt maxInt clamp` with result refinements; semiring/ring/order laws as theorems |
| `std::option`, `std::result` | `Option a`, `Result e a` and their combinators |
| `std::eq`, `std::ord` | lawful classes `Eq` (default `ne`; laws `eq_refl eq_symm eq_trans ne_eq`) and `Ord extends Eq` (defaults `lt ge gt`; laws `le_total le_trans le_antisymm lt_def ge_def gt_def`); instances for Int, Nat, Bool, Char (and `Eq String`), each proving the laws; `maxOf minOf`; Int order lemmas |
| `std::list` | `List a`: `length map filter foldl foldr append reverse head sum anyOf allOf elem insertSorted sort take dropFirst replicate compose occurrences isSorted`; `Eq (List a)`; laws at every element type `append_nil append_assoc length_append map_append length_map foldr_append filter_append`, `map_fusion` (an `@[law]` the optimizer applies at any type), `sort_permutes` (every `Eq` and `Ord`) and `sort_sorted` (every lawful `Ord`, from `le_total` and `le_trans`); `eqList` proves the `Eq` laws from its element's |
| `std::fin`, `std::vect` | `Fin n`; `Vect n a`: `vhead vtail` (non-empty by type) `vmap vsum vtoList` |
| `std::array`, `std::stream` | element-typed arrays `Array a` (`replicate zeros size at update`, Int sums), bounds-checked; generator streams (`Gen s`, `takeGen nth from`) |
| `std::char` | `Char` (a Unicode scalar value): `code fromCode isScalar replacement`, ASCII classes and case mapping, `isWhitespace digitValue utf8Width toString` |
| `std::string` | UTF-8 byte strings: `byteLength byteAt concat slice equals isEmpty`; lossy decoding `decodeAt foldChars chars charCount isValidUtf8`; the linear `Builder` (`builder addByte addString addChar addInt build`, amortized O(1) appends in place) with `fromChar fromChars showInt`; `parseInt` (exact over Int, None outside it); `startsWith endsWith indexOf contains` (Rabin–Karp), `split lines trim trimStart trimEnd join`; byte order `compare` and `Ord String`; laws of length, bytes, concatenation, slicing and parsing |
| `std::hash`, `std::hashmap` | lawful class `Hash extends Eq` (`hashOf`, law `hash_eq`: equal values hash alike; instances Int, Nat, Bool, Char, String; deterministic wyhash v4 `hashWord hashBytes`); `HashMap k v`: open addressing with linear probing at most 7/8 full, backward-shift removal, each slot's full hash cached: `empty size isEmpty lookup lookupOr member insert remove fold toList keys values fromList`, updated in place when used linearly |
| `std::vec` | growable vectors `Vec a` (one buffer, doubling): `empty size capacity isEmpty push get getOr set last dropLast clear reserve pushAll fromList toList foldl map append`, updated in place when used linearly; laws `size_empty size_push get_push_last` |
| `std::effects` | effects `State Exn Counter Trace Atom Contract AgentAction` and handlers `runState runCounter catchExn ignoreTrace degradeContract allowActions` |
| `std::io` | the native effect `Io` (`write writeInt writeChar read readAll poll`, and `open close put stat unlink rename mkdir readDir args environ clock sleep exit` behind std::os); its default handler at the entry makes direct system calls — Linux natively, WASI preview1 on Wasm — through a static standard-output buffer (choices.md C18). The class `Display a` (`display : Int -> a -> () ! {Io}`) with instances for String, Int, Nat, Bool, Char and `List a`; `print println eprint eprintln` take any `Display` value and are specialised to its instance (no dictionary, no indirect call). Functions: `print println eprint eprintln readStdin readAllStdin` |
| `std::os` | files (`openRead createFile openAppend closeFile writeString readToEnd readFile writeFile appendFile fileSize isDirectory isFile exists modifiedTime removeFile removeDir renamePath createDir listDir`), the command line (`arguments programName`), the environment (`environment lookupEnv`), clocks (`now monotonic`), `sleepNanos sleepMillis exitWith`; failures are `Result IoError a` (`IoError`: `NotFound PermissionDenied AlreadyExists IsADirectory NotADirectory DirectoryNotEmpty BadDescriptor NoSpace InvalidArgument OtherError`, codes the Linux errno numbers on every target) |
| `std::math` | classes `Semigroup Monoid Group Ring` with Int instances and their laws; `mpower power gcd isqrt` (`isqrt n * isqrt n ≤ n` proved); `power_zero`, `power_one`, `gcd_zero_*` |
| `std::verify` | e-graph laws (`@[law] theorem add_zero` …) the optimizer uses in a program importing the module; lemmas for proofs |
| `std::platform` | popcount/clz/ctz, atomics, float conversions and square root over the target intrinsics |
| `std::persistent` | `PMap v`: persistent maps from Int keys, big-endian Patricia tries (shape fixed by the key set, depth ≤ 64, one path copied per update; ascending folds): `empty singleton insert insertWith lookup lookupOr member delete adjust bindings isEmpty foldBindings entries entryKeys entryValues fromEntries unionLeft mapValues`, laws `lookup_empty lookup_insert insert_insert`; the measured family `Persistent DS M` (a Patricia trie from Int to Int whose branches cache their measure, combined in key order) with class `Measured` (instances `sizeMeasured totalMeasured`, monoid laws), smart constructor `bin`, `pinsert plookup pmeasure pmeasureBelow remeasure`, laws `plookup_pinsert pmeasure_bin`; `PVec a`: radix-balanced persistent vectors (leaves of 32 elements under 4-way inner nodes, a tail of the last 1–32): `vempty vsize vget vgetOr vpush vset vpop vlast vpushAll vfromList vtoList vfoldl`; effect `Persist` (update histories the §34.3 checks read) |
| `std::bitemporal` | `Bitemporal T V Tx` histories of `Fact`s, newest record first; `asOf validAt bitemporalAt` return the distinct types `Valid T`, `Tx T` and `Option T`; erasure laws `bitemporal_asOf bitemporal_validAt` |
| `std::codec` | class `Codec` (instances `plainCodec deltaCodec rleCodec`, each with its proved round trip); the family `Compressed T C`; `Column` with `store storeDelta storeRle values columnSum columnCountBelow` and their laws |
| `std::table` | `Table Row` over structure rows; `select project sumBy joinOn` and the fused loops `selectSumBy selectProject` with the fusion laws |
| `std::grammar` | binary layouts (`Format`, `Field`, `Example`) with `parseFormat printFormat`; grammars (`Grammar`, `Rule`, `Sym`, `Sentence`, `Equivalence`) with the right-linear recognizer `recognize` |
| `std::solve` | finite-domain problems (`Problem`, `Constraint`, `Domain`) and effect `Solve` |
| `std::storage`, `std::online` | erasure codes, stripe steps, placements and repair plans (effect `Storage`); paging policies and workloads (effect `Online`) |
| `std::compressed` | run-length encoding with sums computed on the encoding; `decode` and the round trip `decode_encode_roundtrip` |
| `std::provenance` | provenance semirings (`ProvSemiring`, the counting instance and its class laws stated with `plusOf timesOver plusNone timesSingle`), annotated values, issued `Token`s and the effect `Lineage` |
| `std::ltl` | LTL formulas and a monitor over finite traces by formula progression; monitor soundness for `LTrue LFalse`, `Holds p`, `Always (Holds p)` against `holdsNow holdsAlways` |
| `std::temporal` | `Formula e` (`Atom Top Bottom Not And Or Next Always Eventually Until`) over a program's event type and the parameterised effect `Temporal e` (`property observed`); the compiler emits each property's monitor `p_monitor` and shield `p_shield` as HILANG |
| `std::shape` | the reductions `sumCols sumRows` and the axis-dispatching `reduceAxis` over the builtin `Matrix`; regions (`Piece Partition RegionUse Access Privilege`) and effect `Regions` |
| `std::resilience` | supervisors (`Supervisor`, `Strategy`), approximate `Stage`s and `QoS` goals; effect `Resilience` (`supervise crash stage goal observe upgrade`); `@[upgrade(old)]` replaces a function by dynamic update |
| `std::energy` | `Core Sample Platform` for `@[slo(µs)]` pipelines of `@[phase(kcycles)]` functions |
| `std::rt` | mixed-criticality task sets (`RtTask Criticality Scheduler Mode Crossing`) and synchronous-dataflow streams (`Channel Overflow Clock`); effect `RealTime` |
| `std::norms`, `std::edge` | institutions (`Institution Norm Modality Assignment Mission Precedence Sanction Act`, effect `Institutional`); topologies and services (`Topology Node Link Tier Service Replication`, effect `Edge`) |
| `std::bdi`, `std::llm` | literals, refinements, plans, shields, dialogs and messages (effect `BDI`); schemas (`Schema FieldKind Constraint Relation`), templates with typed holes, guards and proposals (effect `LLM`) |
| `std::p4`, `std::mech` | P4 pipelines (`Pipeline Parser ParserState Transition Next Table Entry Action Primitive Register Policy Decision`, effect `P4`); mechanisms whose allocation and payment are HILANG functions (`Mechanism Payment TieBreak`, effect `Market`) with `wins setBid thresholdFrom criticalPayment` |
| `std::agent` | toolboxes (`Tool Policy Origin Toolbox`), typed actions (`Action ActionKind`), `AttackSuite`; effect `Agent` (`call ask confirm propose execute commit compensate abort benchmark`); sessions are `@[grants(c…)]` functions, skills `@[skill]` |
| `std::session` | the request/reply protocol and its role combinators |
| `std::sparse` | `SparseTensor Index Format T` (formats `Coo Csr`, a fill value and stored entries): `filled sget sset nnz reformat`; laws `get_set set_set get_filled get_reformat` |
| `std::quantized` | `Quantized T bits Scheme eps` (a bits-wide code within eps of its value): `quantize dequantize widen qmin qmax`; laws `quantize_ge_min quantize_le_max quantize_exact widen_keeps` |
| `std::dist` | finite distributions `Dist` (`Bernoulli` in thousandths, `Categorical` weights, `Uniform n`); effect `Prob` (`flip flipParam factor reject`); models draw with `sample sampleParam` and condition with `observe condition score`; `mechanism` binds an SCM's treatment; inference handlers `enumerate` (exact, multishot), `importance seed` (likelihood weighting) and `derivative` (expectation and its derivative in the parameter, dual numbers); result functions `indicator always real` |
| `std::nn` | fixed-point networks (`Dense`, `Layer`, `Network`; values in thousandths, division truncating): `forward classify argmax`; quantized networks (`QDense bits`, `QLayer`, `QNetwork`) over `Quantized Int bits Saturating 0` codes with `qforward`; claims `Robustness GlobalRobustness Perturbation ShiftBound` (metrics `Linf L2 Wasserstein Hellinger`), quantization targets `Quantization` run through `infer`, and `Controller` loops |
| `std::fair` | `Decision` (group, outcome, prediction) returned by population models with `@[parity(ε)]`, `@[opportunity(ε)]`, `@[admissible(x)]` contracts; `Audit` decisions and `Pipeline` stages |
| `std::federated` | round configurations `Round` (`Aggregate`, `Filter`), privacy `Budget`, effect `Federated` (`broadcast train clipUpdates addNoise upload aggregate account`); class `Mergeable` (instances `sumMergeable meanMergeable`) with proved associativity, commutativity and unit |
| `std::parallel` | pipeline workloads: `Op Device Link Reshard Workload` and layouts `Sharding` |
| `std::consensus` | `Consensus FaultModel Guarantee` (`Crash Byzantine`, `Agreement`): `replicas faults quorum decides crashSafe byzantineSafe`; quorum-intersection laws |
| `std::transaction` | `Transaction Isolation Policy` (levels `Serializable Snapshot ReadCommitted ReadUncommitted`, policies `Abort Wait`) over persistent maps: `commit andThen`; laws `commit_empty commit_andThen read_own_write` |
| `std::task` | structured task trees `Tree` (`Work Par Scope`) and their meaning `run`: `live` gives every scope its token of three Shared words (cancellation flag, failure count, task-local value) before anything runs, so a scope reaches its own token and its nested scopes' through the tree; `cancelled taskLocal`; graded cancellation past a scope's failure budget |
| `std::float`, `std::vector`, `std::field` | `Display Float`, the shortest round-tripping decimal (Schubfach, choices.md C14); whole-array maps, zips, folds and sums that `vector-fuse` fuses into one loop; the prime field F_p, p = 2^61 − 1, of `@[zk]` and `@[ivc]` circuits |
| `std::ffi`, `std::bpf`, `std::sbi` | C pointers and the byte buffers HILANG lends C (choices.md C21); eBPF program contexts, maps and the helpers behind the native effect `Bpf` (C19); the SBI v2.0 calls of `riscv64-unknown-none-elf` (C15) |
| `std::genref`, `std::heap`, `std::pmem`, `std::lens`, `std::refcap` | generational references (a stale read exits 79); heaps of one-word cells with separation-logic specifications; persistent memory and crash consistency; lawful lenses; Pony-style reference capabilities |
| `std::stm`, `std::ledger`, `std::dataflow`, `std::pim` | software transactional memory over `Shared` words; ledgers of linear assets; timely and differential dataflow graphs; processing-in-memory placement |
| `std::ad`, `std::snn`, `std::quantum`, `std::analog`, `std::embedded`, `std::hw` | forward-mode differentiation (`jvp`) of `@[grad]` functions; spiking neural networks; programs over linear qubits; hybrid analog/mixed-signal models; synchronous dataflow, reactors, intermittent task chains and floating-point error specifications; the HLS (`@[hls]`) and CGRA (`@[cgra]`) targets |
| `std::secure`, `std::tee`, `std::protocol`, `std::privacy`, `std::shader` | secure-compilation components and trust boundaries; enclave interfaces; Dolev–Yao protocol models and their implementations; differential-privacy releases and budgets; GPU shaders over typed coordinate frames |
| `std::driver`, `std::replay`, `std::debuginfo`, `std::codegen`, `std::synth` | device register maps, MMIO windows and protocol state machines; deterministic record and replay; optimization records for debugging optimized code; learned code-generation advice the compiler validates; synthesis problems from examples, sketches and grammars |

Every module outside the library opens `std::prelude` implicitly; the module attribute `@[no_prelude]` opts out (bootstrap and freestanding code). `@[open] import p` makes the names of `p` (and of what it opened) usable unqualified, below the module's own declarations and the builtins; a short name two opened modules both define must be qualified. A module keeps only the library declarations it reaches (by reference, instance resolution or a proof's citation), so a program that uses nothing from the library elaborates to exactly the CORE — and the binary — it would without it. Imported declarations, the library's included, are linked under their qualified names and re-certified with the importing module, so its manifest carries their certificates. Operations are resolved by name across a program: a program that imports `std::effects` or `std::session` does not declare operations of the same names.

## Appendix C — Coverage matrix for core sections

| `implementation.md` section | Specification section |
|---|---|
| §0–§1 goals/axioms | §0, §2.6, §4.5 |
| §2 research foundation | §0.6, §2.6–2.11, §8.6 |
| §3 language spec | §1, §2 |
| §4 compiler architecture | §4 |
| §5 targets/ELF | §5 |
| §6 toolchain | §7 |
| §7 Rust implementation plan | §9 |
| §8 verification | §8 |
| §9–§10 phases/risks | §10, §11 |
| §A–§F appendices | §12 |
| §§13–52 research addenda | §8.6, Appendix A, Appendix B |
| §11 2026 state-of-the-art addendum | §0.6, §1.3, §2.6–2.11, §4.5, §8.6 |
| §12 requirement coverage audit | Appendix C, §12.4 |

**End of specification.**
