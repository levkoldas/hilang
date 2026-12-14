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
| No IR schemas | §4.2 gives Go-struct definitions for every IR layer |
| No pass contracts | §4.3 defines the `Pass` interface and group contracts |
| No ABI | §5.1–5.3 freeze calling conventions, frame layout, handler ABI |
| No ELF byte layout | §5.4 specifies headers, sections, segments, relocations |
| No verification format | §8 gives certificate CBOR schema and kernel algorithm |
| No build order | §10 gives phases with executable acceptance tests |
| No library API decisions | §9.2 pins Go modules and exact usage |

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
IDENT       ::= (Letter | '_') (Letter | Digit | '_' | '\'' | '!' | '?')*   -- not '_' alone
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

Directive ::= '#' IDENT (IDENT | INT | STRING | '|')*
Supported directives: `#lang`, `#target`, `#solver`, `#fuel`, `#emit`, `#opt`.

Reserved words (non-exhaustive, full list in `choices.md`):
`module import where effect handler data type fn let let0 let1 in if then else match with
theorem lemma law measure proof by total partial requires ensures decreases termination_by
decreasing_by region borrow consume revoke atomic revise protocol session cap feature target
attribute macro comptime quote unquote synthesize hls transaction agent_action crypto_protocol
temporal bitemporal qos approx reliability fairness shift lineage storage stream analog
mixed dqc qec for all some prop sprop pure linear erased unrestricted true false perform resume drop inl inr tick synchronous handle`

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
  every other `where` block is indented.
- A declaration, a layout block, and the arms of a `match` each set a layout column. A line
  whose first token is right of the innermost column continues the current statement (the
  result type, effect row, contracts and `=` of a declaration may each start such a line); a
  line at the column starts the next statement or arm; a line left of it closes the region.
  `then`, `else` and `in` continue the statement even at the column, so `else` may sit under
  its `if`.
- Inside `( )`, `[ ]` and `{ }` line breaks are insignificant, except that a layout block or
  `match` opened inside them sets its own column.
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
                | region_decl
                | feature_decl
                | target_decl
                | macro_decl
                | instance_decl
                | measure_decl
                | research_decl
                | structure_decl
                | class_decl
                | mutual_decl )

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
telescope_binder ::= '(' mult? IDENT ':' type ')' | '{' IDENT ':' type '}'
ctor ::= IDENT ':' type

type_decl ::= 'type' IDENT binders? '=' type

fn_decl
  ::= attribute* ('total'|'partial'|'pure')* 'fn' IDENT binders?
      ((':' | '->') type)? ('!' row)? ('[' grade_expr ']')?
      contract* ('=' body | 'where' NEWLINE INDENT {decl} DEDENT)
contract ::= 'requires' formula | 'ensures' formula | 'decreases' term
           | 'termination_by' term | 'decreasing_by' tactic_block
           | 'allocation' '≤' grade_expr | 'stack' '≤' grade_expr
           | 'flow' '{' flow_clause '}' | 'constant_time' '(' term ')'
           | 'proof_budget' INT | 'solver' ('z3' \| 'cvc5' \| 'both')
           | 'hint' '[' IDENT (',' IDENT)* ']'
           | 'no_race' | 'no_syscall' | 'no_alloc'
           | 'target' '(' QIDENT ('\|' QIDENT)* ')'
           | 'abi' '(' IDENT ')' | 'align' '(' INT ')'

theorem_decl ::= 'theorem' IDENT binders? ':' (formula | type) ':=' proof
lemma_decl   ::= 'lemma' IDENT binders? ':' (formula | type) ':=' proof
law_decl     ::= '@[law]' theorem_decl
proof        ::= 'by' '{' tactic* '}' | term
tactic       ::= IDENT tactic_arg*
tactic_arg    ::= IDENT | INT | STRING | term
measure_decl ::= 'measure' IDENT ':' type
structure_decl                           -- an unboxed record; fields in declaration order
  ::= 'structure' IDENT telescope_binder* 'where' NEWLINE INDENT {field} DEDENT
class_decl                               -- resolved statically: no runtime dictionaries
  ::= 'class' IDENT telescope_binder* ('extends' type (',' type)*)?
      'where' NEWLINE INDENT {field | method} DEDENT  -- a method here is a default
field ::= IDENT ':' type
instance_decl
  ::= 'instance' IDENT? binders? ':' type 'where' NEWLINE INDENT {method} DEDENT
method ::= IDENT pattern_atom* '=' body
mutual_decl  ::= 'mutual' {decl} 'end'     -- 'end' at the column of 'mutual'
research_kw
  ::= 'synthesize' | 'hls' | 'transaction' | 'agent_action' | 'crypto_protocol'
    | 'temporal' | 'bitemporal' | 'qos' | 'approx' | 'reliability'
    | 'fairness' | 'shift' | 'lineage' | 'storage'
    | 'stream' | 'analog' | 'mixed' | 'dqc' | 'qec'
research_decl
  ::= research_kw IDENT binders? ((':' | '->') type)? contract*
      ('=' body | 'where' NEWLINE INDENT {decl} DEDENT)
explicit_binder ::= '(' mult? IDENT ':' type ')'
binders       ::= binder+
patterns      ::= pattern+
flow_clause   ::= IDENT ':' IDENT '⇒' IDENT ('.' IDENT)* ':' IDENT
cap_arg       ::= IDENT | INT | QIDENT ('(' attr_value (',' attr_value)* ')')?
tyvar         ::= IDENT
term          ::= expr
tactic_block  ::= 'by' '{' tactic* '}'
gradevar      ::= IDENT
```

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
    | binder '**' type                  -- Σ / dependent pair
    | mult type                         -- 0 T | 1 T | ω T: only a whole binder type or arrow domain
    | type '!' row                      -- computation type
    | type '[' grade_expr ']'           -- graded computation
    | '(' type ')'
    | 'cap' '<' cap_arg '>'
    | 'sess' IDENT ('<' type '>')?
    | 'Stream' '<' type ',' type ',' type '>'
    | 'Bitemporal' '<' type ',' type ',' type '>'
    | 'Array' '<' type '>'
    | 'Compressed' '<' type ',' IDENT '>'
    | 'Quantized' '<' type ',' INT ',' IDENT ',' formula '>'
    | 'Persistent' '<' IDENT ',' IDENT '>'
    | 'lens' type type
    | type '+' type                     -- sum of types, or addition of index terms
    | type ('-' | '*' | '/' | '%') type -- index term arithmetic

type_arg ::= QIDENT | tyvar | INT | 'Type' | 'Prop' | 'SProp' | '(' type ')'
           | '{' IDENT ':' type '|' formula '}'
type_arrow ::= '->' | '→' | '=>'        -- => is sugar for nonempty row
mult ::= '0' | '1' | 'ω'
u    ::= INT

forall_binder ::= IDENT | '(' IDENT ':' type ')'   -- an IDENT alone has type Type

binder ::= '(' mult? IDENT ':' type ')'
         | '{' IDENT ':' type '}'        -- implicit
         | '[' IDENT ':' type ']'        -- instance/implicit dictionary

row
  ::= '{' label (',' label)* ('|' rowvar)? '}'
    | rowvar
    | '∅'
rowvar ::= IDENT
label
  ::= 'io' | 'div' | 'time' | 'trace' | 'cov'
    | 'boundcheck_debug' | 'asan_shadow'
    | 'state' '<' type '>' | 'exn' '<' type '>'
    | 'alloc' '<' type '>' | 'atom' '<' type '>'
    | 'net' '<' type '>' | 'contract' '<' type '>'
    | 'stm' '<' type ',' type '>' | 'transaction' '<' type ',' type '>'
    | 'crypto_protocol' '<' type ',' type '>'
    | 'fairness' '<' type ',' type ',' type ',' formula ',' type '>'
    | 'agent_action' '<' type ',' type '>'
    | 'qec' '<' type '>' | 'dqc' '<' type ',' type '>'
    | 'analog' '<' type ',' type ',' type '>'
    | 'enclave' '<' type ',' type '>'
    | 'shader' '<' type ',' type ',' type '>'
    | 'hls' '<' type ',' type '>'
    | 'lineage' '<' type ',' type '>'
    | 'temporal' '<' type '>'
    | 'tla' '<' type '>'
    | 'stream' '<' type ',' type ',' type '>'
    | 'storage' '<' type ',' type ',' type '>'
    | 'qos' '<' type '>' | 'approx' '<' type '>'
    | 'reliability' '<' type '>'
    | IDENT '<' type (',' type)* '>'      -- user-defined extension

grade_expr
  ::= INT | 'ω' | gradevar | grade_expr '+' grade_expr
    | grade_expr '*' grade_expr | '⌈' term '⌉' | '(' grade_expr ')'
    | 'min' '(' grade_expr ',' grade_expr ')'
    | 'max' '(' grade_expr ',' grade_expr ')'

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
fatom ::= IDENT | QIDENT | INT | 'true' | 'false' | '(' formula ')'
```

The `QIDENT type_arg*` production admits exactly the normative constructors listed in §2.10 and declared `data` families; the elaborator MUST reject any other uninterpreted head. Type arguments are terms (`Vect (n + 1) a`, `Vect 0 a`): an `INT` argument is an index, never a multiplicity, and `+` between two index terms is addition.

Formulas are parsed into a tree (comparisons, connectives, quantifiers, arithmetic, applications) carried in the CST with source spans; the elaborator consumes the tree, and a diagnostic about part of a formula carries that part's span. The refinement logic is linear integer arithmetic with `+ - *` over integer literals and atoms (variables and measure/function applications), closed under `¬ ∧ ∨ ⇒`; `/`, `%`, the wrapping operators and `∈ ∉` are outside it and rejected at their span. The quantifier binder forms range over a finite type (`∀ x : Fin n, …`) or a bounded set (`∀ i < n, …` is `∀ i, i < n ⇒ …`, `i` ranging over the naturals); a quantifier is decided by instantiating it over its domain — a conjunction for `∀`, a disjunction for `∃` — which requires a literal bound (`i < 8`, `i ≤ 7`, `Fin 8`) and at most 64 instances (`choices.md` C8). Any other quantifier is outside the decidable fragment and is rejected with a diagnostic at the quantifier.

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
    | 'revise' '(' expr ',' expr ')'
    | 'revoke' '(' expr ')'
    | 'comptime' '{' block '}'
    | 'quote' '{' block '}' | 'unquote' atom
    | 'borrow' IDENT 'in' '{' block '}'
    | 'consume' '(' expr ')'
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

- `comptime { e }` evaluates `e` at compile time in a deterministic sandbox; result MUST be content-hashed into the build key.
- `macro` declarations are hygienic syntax rewriters; expansion MUST preserve source spans.
- `f : A => B` is exactly sugar for `f : A ! {io,state<...> | ρ} B`; the agent MAY choose the default row but MUST record it.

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

**PERFORM**: if `op : (A) -> B` is in row `ε`, then `Γ ⊢ perform op(a) ⇒ B ! ε [1] ⊣ Γ`.

**HANDLE**: handler answer type MUST refine the operation result type; `resume k` has multiplicity `1` unless the handler is declared `handler multishot h`, in which case `k` is unrestricted and its continuation worker may be invoked repeatedly.

**REFINE**: `{v : A | φ}` elaborates to `Σ (v : A). Proof φ`, with `p` produced by the solver and rechecked by the kernel.


**IMPREDICATIVITY**: `Prop` is impredicative and proof-irrelevant; `SProp` is strictly proof-irrelevant. Elimination from linear `Prop` into `Type` is restricted to singleton and proof-irrelevant cases.
**ROW-UNIFY**: rows are unordered, idempotent multisets of labels with optional tail `ρ`. Unification uses ACUI matching; failure is a diagnostic with the conflicting labels.

**ALGEBRAIC-RECONSTRUCTION**: effect-row inference MUST use algebraic reconstruction with the 2026 completeness theorem as its acceptance criterion; ACUI matching is the implementation of that solver, not a heuristic substitute.

**GRADE-CONSTRAINT**: grade constraints are semiring inequalities; solve by LP over Nat/ω, with SMT fallback for `⌈…⌉` expressions. Unsatisfiable constraints are a hard error.

**TERMINATION**: every recursive definition MUST have a metric `μ` in a well-founded order; `decreasing_by` produces a kernel-checked proof that each recursive call decreases `μ`. Mutually recursive functions (a strongly connected component of the saturated-call graph, written in a `mutual … end` block) are checked together: each member gets a measure — its `decreases` metric, or one found by search among its inductive and Int/Nat parameters — all structural or all linear, and every call between members MUST pass a strict subterm of the caller's measured argument (structural, across the types of a mutually inductive block) or make the callee's metric at the call's arguments lexicographically smaller than the caller's while the caller's is non-negative (linear, proved under the call's path condition). A method call of a known instance counts as a call of the instance's method.

**NBE**: definitional equality is decided by normalization by evaluation into a semantic domain: β, ζ (let), ι (match, `if`, projections and recursors on constructors), δ (unfolding of total pure definitions unless the unfolding gets stuck on a neutral argument), arithmetic on literals, η for functions and for structures (a value of a structure equals its constructor applied to its projections), and proof irrelevance. Values are read back to a canonical form and compared. The normalizer is outside the trusted kernel.

**DATA**: `data D (x₁ : T₁) … : Type u where C : …` declares an inductive family. A telescope position is a parameter when every constructor's result has that very variable there, an index otherwise; a constructor's type abstracts the parameters and the index variables it mentions as erased implicit arguments. Each constructor MUST build D with the parameters in place, every field MUST live in D's universe (the least sufficient universe is inferred when none is declared), and D MUST occur only strictly positively. Families that occur in each other's constructor fields form a mutually inductive block (written in a `mutual … end` block); the members MUST share their parameters, the positivity check covers every member, and each member's recursor `D.rec` is the joint one: one motive per member, one minor premise per constructor of the block. A match on a family excludes constructors whose indices cannot equal the scrutinee's from coverage and checking.

**STRUCTURE**: `structure S (params) where f₁ : T₁ … fₙ : Tₙ` is the single-constructor family `S.mk : (f₁ : T₁) → … → (fₙ : Tₙ) → S params`; later field types may mention earlier fields. Each field has a projection `S.fᵢ : {params} → (self : S params) → Tᵢ[fⱼ := S.fⱼ self]`, generated by the elaborator and admitted by the kernel only in the form `match self with | S.mk f₁ … fₙ => fᵢ`. `{ f₁ := e₁, … }` builds `S.mk` (S from the expected type, or the one structure with exactly those fields), evaluating the initializers in the order written; `e.f` and `e.i` (1-based) project.

**CLASS / INSTANCE**: a class is a structure whose fields are its superclass instances (`toD : D a` for `extends D a`) followed by its methods; its projections take the instance as an instance argument (`[self : C a]`), and a method is called by its bare name. `instance name? binders : C T where m args = e` defines the function `name.m` per method (a missing method takes the class's default; without one the instance is rejected) and `name : binders → C T`, the constructor applied to the superclass instances and the methods. An argument for an instance binder is resolved at elaboration by a deterministic depth-bounded search: the locals of a class type and their superclass projections, innermost first, then the instance table in declaration order, recursively for the matching instance's own instance binders. Two instances of a class whose heads unify overlap; the later one is rejected where it is declared, so a goal has at most one global solution. No instance matching is an error at the use.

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
    | smt_cert(hash, solver, proof_bytes) | induction p | coinduction p
```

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
| `Stack` | Nat ∪ {ω} | frame bytes |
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
S ::= !A.S | ?A.S | ⊕{l:S,…} | &{l:S,…} | end | μX.S
dual(!A.S) = ?A.dual(S) ; dual(⊕{l:S}) = &{l:dual(S)}
```

Well-formedness rules:

1. Every channel endpoint has multiplicity `1`. A session operation takes the endpoint as an extra first argument, ahead of the operation's declared parameters; a receive given only the endpoint returns the operation's result type.
2. A send is admitted only in `!` state; a receive only in `?` state.
3. Branch/choice labels MUST be disjoint and exhaustive.
4. Session fidelity, progress, and no-orphan-message proofs are kernel-checked.
5. Consensus protocols additionally carry `FaultModel` and `Guarantee` refinements (Verdi/IronFleet style).

Capabilities:

- No ambient authority. Every device, MMIO range, interrupt, syscall wrapper, network action, and subagent delegation MUST be a `cap<…>` argument.
- Role lattice: `iso` (transfer only), `val` (immutable shareable), `box` (readable shareable), `trn`, `tag`; deny-capability rules MUST be enforced by F11.
- A textual string from untrusted data MUST NOT grant authority (`hiagentsec`).
- Capabilities support linear `revoke` with dynamic authority state typechecked at the use site; session endpoints and MMIO capabilities may be temporarily granted and revoked.

### 2.8 Refinement provenance, temporal, and bitemporal types

- `lineage<K,V>` carries a semiring provenance annotation; `forgery-prevent` MUST reject user code that modifies or fabricates provenance.
- `temporal<LTL>` properties are checked by runtime monitors generated from the spec; `tla<Spec>` models are validated by TLA-style model checking.
- `Bitemporal<T,ValidTime,TxTime>` distinguishes truth in the world from recorded belief. Query operators `asOf`, `validAt`, and `bitemporalAt` MUST return distinct types.

### 2.9 Proof automation

Allowed tactics: `omega`, `simp`, `induction`, `cases`, `coinduction`, `refl`, `assumption`, `rewrite`, `exact`, `smt`, `cegis`, `mcts`, `sketch`, `component`.

`induction x` works over `Nat` and every inductive type or family, building the motive from the goal; `cases x` is case analysis. `simp` rewrites with the named laws, the hypotheses (the induction hypothesis included) and the equation lemmas of total recursive functions, simplifying each case under its condition; `exact l` closes a goal by the laws `l`. A proof with no tactics left is completed automatically (hypotheses, arithmetic, simplification, case analysis on data variables).

Automation rules:

1. Neural/LLM/MCTS provers propose proof terms or tactics only.
2. Every proposal MUST be rechecked by the kernel before admission.
3. Failed attempts are stored with diagnostic proofs for `failed-attempt-reuse`.
4. Examples elaborates to refinements; example consistency is not correctness (`synthesis-soundness-check` is mandatory).
5. Proof budgets (`proof_budget`) bound search deterministically.

### 2.10 Built-in type constructors

The following constructors are normative built-ins and MUST be recognized by the elaborator and kernel:

`Vect`, `Fin`, `List`, `Array`, `Stream`, `Matrix`, `SparseTensor`, `Compressed`, `Quantized`, `Persistent`, `Bitemporal`, `Lens`, `Option`, `Result`, `Σ`, `Π`, `cap`, `sess`, `protocol`, `region`, `effect`, `Proof`, `Measure`, `Reliability`, `FormalPower`, `Shift`, `Qubit`, `QCode`, `Analog`, `MixedSignal`, and the sum constructor `+`.

`Vect`, `Fin`, `List`, `Option` and `Result` are inductive families declared by the standard library (`std::vect`, `std::fin`, `std::list`, `std::option`, `std::result`) and in scope through the prelude (Appendix B); `SparseTensor Index Format T` and `Quantized T bits Scheme eps` are families of `std::sparse` and `std::quantized`, used after importing them; the others are provided by the compiler.

User-defined constructors MUST be canonicalized into one of these kinds or be rejected.

`Array T` (also written `Array<T>`) is the type of arrays of T: one machine word per element (an Int, Nat or Bool value; a Float's IEEE-754 bits; a String's or data value's pointer). Bare `Array` is rejected. The builtins `array_new n x` (n copies of x), `array_len`, `array_get` and `array_set` take T as an erased implicit argument and are monomorphized away (choices.md C13).

### 2.11 Standard effect-label catalog

In addition to generic user labels, the following labels MUST have built-in semantics:

`io`, `div`, `time`, `trace`, `cov`, `boundcheck_debug`, `asan_shadow`, `state<S>`, `exn<E>`, `alloc<R>`, `atom<L>`, `net<S>`, `contract<S>`, `blame<E>`, `stm<I,C>`, `transaction<I,L>`, `crypto_protocol<M,A>`, `fairness<M,A,Y,ε,D>`, `agent_action<C,P>`, `enclave<A,I>`, `shader<Stage,G,U>`, `qec<C>`, `dqc<N,E>`, `analog<ODE,Ev,Clk>`, `hls<T,A>`, `lineage<K,V>`, `temporal<LTL>`, `tla<Spec>`, `stream<R,B,C>`, `storage<C,L,S>`, `qos<QoS>`, `approx<QoS>`, `reliability<R>`.

Labels MAY mention term-level refinements and grades (for example `exn<E(v)>`); the row solver MUST handle dependent labels.

The `contract<Spec>` effect has defined on-violation behavior selected by the handler: `trap`, `degrade`, or `escalate`. It is a declared effect, never an implicit assertion.


---
## 3. Memory model (no GC, no RC)

### 3.1 Regions

- Every dynamic allocation belongs to exactly one region.
- A region has `base`, `size`, `alignment`, `state ∈ {Open, Sealed}`, and a linear `RegionToken`.
- `region r where e` opens `r`; exiting resets it. `reset r` is the only deallocation operation for bulk storage.
- `drop x` deallocates a single linear value at its last use.

### 3.2 Ownership and multiplicity

| Multiplicity | Runtime representation | Reclamation |
|---|---|---|
| `0` | none | n/a |
| `1` | owned pointer/value with linear token | `drop` at last use |
| `ω` | copyable value | never dynamically reclaimed unless inside a region |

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

```go
type QueryKey struct {
    Kind    string
    Inputs  []Hash   // canonical, sorted
    Version uint64
}

type QueryResult[V any] struct {
    Value    V
    Evidence Evidence
    Deps     []Hash
}

type Context struct { Read func(Hash) ([]byte, error) }
type Query[V any] interface {
    Name() string
    Compute(ctx *Context, k QueryKey) (QueryResult[V], error)
}
```

Rules:

- All query results stored in CAS keyed by BLAKE2b-256 of canonical CBOR of `QueryKey`.
- Dependencies tracked via `ctx.Read(hash)`; invalidation is content-based.
- Queries run sequentially; each key is single-flight (concurrent callers of one key compute it once); output MUST be independent of scheduling.
- The store is file-based: blobs under `objects/<hash>`, the query index under `refs/<key-hash>` (value and evidence addresses); writes are atomic (temporary file and rename). An empty cache directory keeps the store in memory for one compilation.
- Persistent query spine (`internal/backend/spine.go`), per function, every input the CAS address of a blob: `EGraph(functionText, lawSet, target+cpu, pureCallees; version) -> e-graph blob`, `Saturate(egraphHash; ruleVersion) -> saturated blob + rule claims`, `Extract(saturatedHash, costTable; version) -> function text`, `CFGEquality(functionText, calleeCallClasses; version) -> function text + report`, `Optimize(functionText, context; version) -> function text + report + validation records`, where the context is the target, CPU, optimization level, law set and, per callee, its current text hash, purity, mod/ref summary and call class. Re-saturation is incremental per function e-graph across rule versions: a newer rule version continues from the e-graph an older one saturated. Extraction minimizes per-target latency then work (`opCost`), ties broken by class index.

### 4.2 IR layers

Each IR layer is the data structure of the code that produces and consumes it; there are no parallel schema structs. `internal/ir` holds only the shared vocabulary:

```go
type IRKind uint8
const ( SURF IRKind = iota; CORE; ELAB; MIR; LIR; OBJ )
type NodeID uint64
type Span struct { File hash.Hash; Lo, Hi uint32 }
type Mult uint8
const ( Erased Mult = 0; Linear Mult = 1; Unrestricted Mult = 2 )
type GradeOp uint8
const ( GZero GradeOp = iota; GOne; GInf; GAdd; GMul; GCeil; GMin; GMax; GVar )
// Module is the unit passed between passes; Hash is hash.Bytes(Data).
type Module struct { IR IRKind; Data []byte; Hash hash.Hash }
```

| Layer | Representation | Invariants (enforced by) |
|---|---|---|
| `SURF` | `syntax.File` (`internal/syntax/cst.go`) | concrete syntax with exact source spans; no typing semantics |
| `CORE` | `core.ModuleData` / `core.Term` (`internal/core/ast.go`), canonical CBOR on the wire (`core.Encode`) | well-typed and proof-checked (`core.Check`) |
| `ELAB` | CORE with every metavariable solved and every constraint discharged | as CORE |
| `MIR` | `backend.Module` / `backend.Function` (`internal/backend/types.go`) in SSA form | first-order (`checkInst`), monomorphic through the uniform 64-bit word representation, region-explicit (`verifyRegions`), proof-free, value-typed (`verifyTypes`), SSA (`verifySSA`) |
| `LIR` | the same types after `destroySSA` and `Allocate` | no dependent types or effect rows (`ValidateModule`), register-typed (`checkLIRTypes`) |
| `OBJ` | the ELF or Wasm image `codegen` emits, with the manifest note | proof chain recheck (`himanifest`) |

Effect lowering and grade decisions happen inside the backend's CORE→MIR build stage; they are not separate layers.

### 4.3 Pass framework

```go
type Invariant struct { Name string; Check func(*Context, ir.Module) error }
type Pass interface {
    Name() string
    In() ir.IRKind
    Out() ir.IRKind
    DependsOn() []string
    Preconditions() []Invariant
    Postconditions() []Invariant
    Rewrites() Relation  // the relation a transforming result is checked against
    Run(*Context, ir.Module) (Outcome, error)
}
type Outcome struct { Module ir.Module; Status Status; Reason string; Artifact []byte; Diagnostics []Diagnostic }
```

A pass only computes. `pass.Execute` checks the preconditions, runs the pass, checks the postconditions, and issues the pass certificate itself: its proof is the canonical record of the pass name, the relation, and the content addresses of input, output and artifact. The certificate is accepted only when a checker that shares no code with the pass recomputes that record from the input and output bytes and re-establishes the relation from them:

| Relation | Used for | Checker |
|---|---|---|
| `identity` | checks and analyses (status `checked`, `domain`) | output bytes equal input bytes |
| `kernel-readmitted` | CORE mid-end rewrites (`core/midend.go`) | `core.Check` re-admits the output |
| `proof-erased` | `check-erasure` | the input is admitted and the output is its `core.EraseProofs` |
| `backend` | backend passes | the backend stages' validation claims re-check from their payloads (`cert.ReflCert.Verify`) |

A pass result has one status, recorded in the manifest: `transformed`, `checked`, `domain`, `declined` (with its reason; no certificate) or `unverified` (a backend lowering stage whose validation record is marked unverified: no proof validates it and it cannot be undone; reason recorded, no certificate — an unproved optimization is undone instead). A rewrite whose relation does not hold is refused: the module is kept and the pass is declined with the checker's reason. A certificate relying on a claim that is not a proof (any relation without a checker) is rejected (`cert.ErrNotProof`) and fails the compilation, as does a backend record that changes a function without a claim and is not marked unverified. Every pass of the inventory is implemented by one mechanism (`docs/reference/pass-classification.md`): a frontend check re-run on CORE, a CORE rewrite, a domain analysis of the module's trace data, a backend stage, or none — then it is declined with "no implementation on HILANG CORE". `hic` prints the counts per status.

Pass manager rules:

1. Topologically sort passes by declared dependencies (`Registry.Order`); among ready passes the document order decides.
2. Each pass result MUST carry a certificate checked as above, or be recorded as declined or unverified with its reason, or fail with a structured diagnostic.
3. A pass MAY decline a function; reason MUST be recorded in the manifest.
4. `--opt=0` disables optimization passes but keeps all checks; the default is `--opt=4`, every pass (A15). A level's plan (`passes.Plan`) runs a backend pass exactly when the backend runs one of its stages at that level (`backend.StagesAt`).
5. A pass MUST NOT decline or truncate work for compile time or a small expected gain (A15); only memory bounds, termination bounds and binary cost models may limit it.

### 4.4 Optimization contract

- Built-in rewrites enter the e-graph only when each instance is BDD-proven or satisfies the magic-division hypothesis; user laws enter as kernel-proved.
- Extraction minimizes per-target latency then work (`opCost`); ties broken by class index.
- Superoptimization candidates MUST be validated under the function precondition.
- No transformation may introduce GC, RC, write barriers, finalizers, or safepoints.
- No transformation may introduce run-time work whose inputs are known at compile time (A14): CPU-feature checks, dispatch between code versions for different machines, or guards for facts that are already proved. Instruction selection MUST use the target CPU's features (§5.1) and MUST NOT emit a fallback for machines without them.
- The four mandatory optimizer capabilities from `IMPLEMENTATION.md` §11.2 are `cfg-egraph`, whole-module e-graph inlining, tensor rewrite rules, and persistent/versioned e-graphs. LLM-guided strategy/rewrite synthesis is **optional** and disabled by default; it is enabled only by `--llm-strategy` recorded in `choices.md`. Generated strategies are untrusted and MUST be SMT- or kernel-proven before entering the law set; any enabled capability MUST emit a validation certificate.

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

Per-domain optimization targets are inherited from `IMPLEMENTATION.md` §§13–52 and MUST be encoded as grade instances (§2.6). The pass manager minimizes a weighted sum of grades, where weights are declared in the build file and content-hashed.



### 4.6 Purpose-built semantic backend

HILANG's primary release backend is `hilang/internal/backend`, a custom stack that
consumes CORE terms directly and exploits the language's semantic facts instead
of lowering to a generic compiler IR first. Native ELF emission and LLVM IR
emission remain selectable output paths, but they are no longer the source of
optimization decisions.

The backend pipeline is:

1. **Semantic fact extraction** — effect rows, grade bounds, refinement facts,
   linearity evidence, and compile-time constant results are copied from the
   checked CORE declaration into `backend.Facts`. If the decoded declaration
   lacks an effect row, it is reconstructed from CORE subterms and canonical
   evidence slots are assigned to closed rows.
2. **SSA construction** — CORE expressions are lowered to basic blocks with
   virtual registers, explicit control-flow edges, and typed terminators.
3. **Semantic optimization** — whole-module small-worker inlining, equality-saturation-style rewrites, dominator-based constant propagation, SSA CSE/GVN/PRE, algebraic identities, strength reduction, self tail-call elimination, dead-code elimination, refinement-informed check removal, and effect-directed cold-path block layout.
4. **Register allocation** — call-aware live-interval allocation at optimization levels 1–3 and PBQP reductions with R1/R2/RN rules at level 4, with a reserved callee-saved register for values live across calls, move coalescing, constant rematerialization, a legality fallback, and spill slots when pressure exceeds the available registers.
5. **Instruction selection and encoding** — target-specific x86-64, AArch64, RISC-V64, eBPF, and Wasm encoders emit compact machine code or modules with relocated branches and aligned frames; block layout separates cold paths using effect rows.

Research basis: e-graphs/equality saturation (`egg`, egglog, DialEgg) supply the rewrite architecture; SSA and multi-level IR design follow MLIR/GlobalISel rationale; live-interval linear scan and PBQP reductions follow mainstream register allocators used by LLVM and Cranelift; algebraic-effect compilation research informs the use of effect rows as optimization and layout facts. The release implementation includes bounded typed equality saturation with cost-based extraction, persistent, versioned per-function e-graph/saturation/extraction queries, effect-aware GVN/PRE, fixed-point SSA optimization with natural-loop LICM and BDD-proven bounded superoptimization, call-aware linear scan, PBQP reductions, closed tail-resumptive and explicit multi-shot handler lowering, and all 52 executable semantic domain suites via `hitest --domains`.

Backend selection is explicit via `--backend=custom|llvm`. The default
is `custom`; release ELF artifacts are produced through the custom backend and
the existing deterministic ELF writer. `llvm` emits LLVM IR and native object
files through the preserved LLVM path. The custom backend emits x86-64, AArch64, RISC-V64, eBPF, and complete Wasm32/Wasm64 modules; all nine target triples are served by the semantic backend path.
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

`native` is the default and resolves from the host's `/proc/cpuinfo` to the features above; it MUST be rejected when the triple's architecture or OS differs from the host's (cross and freestanding builds MUST name a CPU). Wasm and eBPF triples MUST reject `--target-cpu`: their instruction sets are fixed by the triple. The resolved feature list MUST be hashed into the compilation's query keys and recorded in the manifest. Instruction selection per feature is normative in `IMPLEMENTATION.md` §5.1.

### 5.2 HILANG handler ABI

No register is reserved for a handler environment (choices.md C11): every register outside the encoders' scratch set is allocatable (scratch: x86_64 R10/R11; aarch64 X8, X16, X17 — X16/X17 are AAPCS64's intra-procedure scratch; riscv64 t0–t2; bpfel r4/r5). Wasm keeps table index 0 for the handler table.

Handlers are resolved at compile time (choices.md C8): `perform op(v)` runs the clause of the handler the evidence specialization selects, in place for a tail-resumptive clause, so no handler record and no handler environment exist at run time. A clause reached by yielding receives the continuation as a value (a defunctionalized closure); `resume k v` runs it under the re-installed handler.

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

All tools are Go binaries; all diagnostics MUST be emitted as JSON on stderr and human text on stdout.

| Command | Required flags | Exit codes |
|---|---|---|
| `hic` | `--target=<triple>` `--emit=asm\|obj\|elf\|llvm\|check` (`check`: front and middle end, no code generation; the output is the manifest) `--library` `--separate` `--opt=0..4` `--solver=z3\|cvc5\|both` `--freestanding` `--image=bin\|hex` `--compile-contracts` `--explain` `--llm-strategy` | 0 ok, 1 type error, 2 proof failure, 3 target error, 4 internal |
| `hibuild` | `--config=BUILD.hi` `--cache=<dir>` `--remote=<url>` | 0 ok, 1 plan error, 2 action failure, 3 cache error |
| `hils` | `--stdio` or `--port=<n>` | 0 clean exit |
| `hidap` | `--port=<n>` | 0 clean exit |
| `hitest` | `--suite=<path>` `--cross=<triples>` | 0 pass, 1 fail |
| `hifmt` | `--check\|--write` | 0 ok, 1 diff |
| `hilint` | `--level=warn\|error` | 0 ok, 1 findings |
| `hidoc` | `--out=<dir>` | 0 ok |
| `hirepl` | `--target=<triple>` | 0 clean exit |
| `himanifest` | `verify\|show <artifact>` | 0 valid, 1 invalid |
| all other `hi*` binaries | tool-specific | 0 ok, 1 error |

`--compile-contracts` emits executable monitors from `requires`/`ensures` before the implementation is compiled; the monitor hashes are part of the artifact manifest. `--explain` emits structured JSON explanations of inference and proof decisions and is part of the stable `pkg/api` surface.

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

`hic` writes its output only after a successful compilation (to a temporary file renamed into place), so a failed compilation leaves no output file. Several inputs compile to one output only when they form one program: every input but one is imported by another (resolved through `--module-path`); otherwise `hic` fails with `E.HIC.PROGRAMS`.

`himanifest verify` extracts the CBOR manifest from the ELF note `.note.hilang.manifest` (or the Wasm custom section `hilang.manifest`), checks the build-id against the manifest digest, and re-checks every certificate independently of the compiler (`pkg/manifest`): the kernel replays the embedded elaborated CORE module, each pass certificate is re-derived from its proof, each backend validation certificate's claims are re-checked from the embedded payloads, and the certificate-chain digest and the sealed translation-validation certificate are recomputed. `--source <file>` additionally checks the source's content address.

### 7.2 LSP server

MUST support: `textDocument/didChange`, `publishDiagnostics`, `hover` (type, effect row, grade, proof state), `definition`, `references`, `inlayHint` (multiplicity/effect/grade), `semanticTokens` (proof/ghost tokens distinct), `codeAction` (synthesize proof, strengthen precondition), `documentSymbol`, `completion`.

Semantic answers come from the elaborated and kernel-checked CORE module, never from surface text:

- `hover` shows the inferred type of the term or binder under the cursor, the binder's multiplicity, and the effect row and grade the elaborator inferred; on a declaration, its elaborated signature with inferred row and grade; on the span of a proof obligation, its proof state (hypotheses, goal, status, solver, certificate).
- `definition` and `references` resolve names through the module's scopes and follow imports into the files the module loader read (module `a::b` is `a/b.hi` on the module path: the document's directory, the workspace root, then the configured directories).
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
- **HILANG scopes.** `Proof` (contracts, and the proof obligations of the function's body with how each was discharged), `EffectRow`, `Grade` (the function's grade and the program's grade bounds) and `Region` (declared regions and the lexical regions active at the stop) come from the elaborated CORE module and grades in the binary's `.note.hilang.manifest`; source positions are mapped only when the source file on disk still has the compiled content address.
- **Output and exit.** The program's stdout and stderr are forwarded as `output` events while it runs; `exited` carries its exit status (128 + n when signal n killed it), including the C2 trap codes.

### 7.4 Build tool

- Config language: Starlark subset (`canonical/starlark`).
- CAS blobs are content-addressed and relocatable: `hibuild` materializes the same store into a project-local directory, shared daemon store, or remote mount without changing action hashes. REAPI workers for x86_64/aarch64/riscv64 are interchangeable action executors. Frontend (Starlark) and backend (executor) remain separate processes.
- Action key: BLAKE2b-256 of canonical CBOR of `{inputs, outputs, tools, env, platform, flags}`.
- CAS: BLAKE2b-256 addressed blobs, zstd compressed.
- Remote: Bazel Remote API v2 + HTTP CAS fallback.
- Sandbox: Linux namespaces + seccomp; no network; read-only toolchain.
- Persistent workers: one `hic --worker` per (tool hash, platform).
- Lockfile: `hi.lock` with source hashes, tool hashes, solver versions, target triples.
- Provenance: SLSA v1.1 attestation in `.note.hilang.manifest`.
- `hibuild` (`internal/build`): BUILD files are Starlark; `load("@std//rules:hi.bzl", ...)` resolves to an embedded prelude defining `hi_library`, `hi_binary` and `hi_test`, and `action(name, srcs, outs, cmd, env)` declares a sandboxed command. HILANG rules run on a persistent `hic --worker` per (hic digest, platform), started inside the sandbox and sent every source and importable module in its requests. The platform in each key is the target triple with the resolved CPU features. Outputs are materialized from the CAS by digest, so a workspace at another path gets the same keys and hits. `--remote` is a cache: REAPI v2 (`grpc://`) or the bazel-remote HTTP protocol (`http://`, `/ac/` + `/cas/`). `--remote-exec` (repeatable) sends actions to REAPI v2 Execution endpoints in turn: interchangeable workers. HILANG rules there run `hic --request`, the worker protocol as one command, with the executor's own hic. The executor must have the same hic digest, which a platform property pins. `hibuild serve --listen ADDR --root DIR` is such an endpoint: Capabilities, CAS, ByteStream, ActionCache and Execution, running actions in the Linux sandbox. Digests are BLAKE2b-256, carried as described in choices.md C7. Every binary embeds its action's provenance (build definition and builder, independent of the executor) under the manifest key `provenance`, and `himanifest verify` checks it. The Linux sandbox is a pivot_root into a directory holding only the declared inputs, with read-only `/usr` and devices, a private `/tmp`, an empty environment except the hashed variables, `no_new_privs` and a seccomp filter failing `socket(2)` for every family but `AF_UNIX` (amd64, arm64). Each provenance statement records what was enforced. A cache hit records only that this build observed no execution. Solvers in provenance are those the compilations reported using. `hi_library` `size` budgets bound the executable-section bytes of dependent binaries; other budget values are recorded in the library interface, not checked.
- Release bundle: host `hi*` binaries, pinned solver/LLVM hashes, three Linux sysroots, freestanding startup and linker scripts for x86_64/aarch64/riscv64, the standard law library, and a reproducibility report.

### 7.5 Complete tool inventory

Base tools: `hic`, `hibuild`, `hils`, `hidap`, `hitest`, `hifmt`, `hilint`, `hidoc`, `hirepl`, `himanifest`, `hiboot`.

Specialized tools (all MUST exist; each follows the CLI contract in §7.1):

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

Total: 55 tool binaries. The authoritative list is the audit table in `IMPLEMENTATION.md` §12.1; this table is an index.


---

## 8. Verification and validation

### 8.1 Kernel

The kernel is the only trusted component. It MUST implement:

1. Type checking of CORE declarations.
2. Proof-term checking (§2.5).
3. Linearity checking (multiplicity discipline).
4. Effect-row well-formedness.
5. Termination-metric validation.

The kernel MUST be under 10,000 lines of Go and MUST NOT call an SMT solver.

### 8.2 Solver integration

- In-process certificate-producing decision procedures (exact Fourier–Motzkin with Farkas certificates over ℚ, Omega test for integer completeness, BDDs for bit-vectors) are the trusted path replayed by the kernel (`docs/spec/choices.md` C4).
- External Z3 and cvc5 solvers are invoked out-of-process over SMT-LIB2 (zero cgo) with deterministic 5s per-obligation timeouts when installed.
- With `--solver=both`, both run; any disagreement with each other or with the in-process decision is a hard error, and `--strict` fails if external solvers are requested but unavailable.
- Every in-process certificate is rechecked independently by the kernel.

### 8.3 Translation validation

Every pass emitting IR MUST produce a `ReflCert` proving semantic preservation under the function precondition. Validator uses SMT with the same solver pair. Failure aborts compilation.

A `ReflCert` is a canonical-CBOR record with fields `version`, `function_hash`, `pass_name`, `before_ir`, `after_ir`, `precondition_hash`, `claims: []Claim`, `solver_certificates: []Hash`, `kernel_check: Hash`. Each `Claim` states an equivalence or refinement relation and carries its SMT proof certificate. The verifier rechecks every claim and the final hash chain before admitting the artifact.

### 8.4 Test suites

| Suite | Content |
|---|---|
| `unit` | parser, elaborator, kernel, IR passes |
| `golden` | source→IR→binary snapshots with hashes |
| `execution` | native x86_64 ELF, QEMU aarch64/riscv64, Wasm/eBPF and freestanding images in ISA simulators with device models |
| `differential` | custom semantic backend vs LLVM path vs direct emitter |
| `property` | QuickCheck-style generators from refinements |
| `metamorphic` | relations from §25.3 |
| `fuzz` | structured parser/IR/ELF fuzzing |
| `repro` | byte-identical rebuilds with varying `-p` |
| `kernel` | accepted/rejected CORE and proof-term corpus |
| `semantic` | reproducible counterexample models for refinements, effects, grades, linearity, sessions, termination, flow |
| `optimizer` | wrong rewrite rejected by validator |
| `backend` | byte-level ELF headers, relocations, and freestanding images |
| `endtoend` | all six targets differential execution plus manifest validation |

### 8.5 Reproducibility gate

Two builds from identical inputs and different parallelism MUST produce byte-identical ELF files. All map iterations MUST be hash-sorted before emission. `hic --repro` enforces this during compilation by rebuilding at `GOMAXPROCS=1` and `GOMAXPROCS=4` and comparing artifact hashes.

### 8.6 Domain-by-domain correctness and performance obligations

Each row MUST have a dedicated test suite and a manifest grade report. `IMPLEMENTATION.md` section numbers are normative for the transformation text.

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

## 9. Go implementation

### 9.1 Module layout

```text
go.mod
cmd/hi*/         55 standalone CLI binaries (one directory per tool)
internal/
  backend/       custom semantic SSA backend (MIR/LIR), e-graph, PBQP/linear-scan regalloc, superoptimizer, encoders, machine-code validator
  build/         Starlark evaluation, action graph, Linux sandbox, CAS, REAPI v2
  bv/            BDD bit-vector equivalence solver
  cbor/          canonical RFC 8949 CBOR codec
  cert/          digest-bound proof and translation-validation certificates
  codegen/       deterministic ELF64/Wasm/eBPF/firmware writer and LLVM IR emitter
  compiler/      driver, pass orchestration, external solver invocation
  core/          CORE AST, trusted kernel, elaboration, unification, QTT, effects, mid-end, proof checker
  dap/           DAP server (ptrace + DWARF 5 + manifest scopes)
  domains/       80+ dedicated domain subpackages covering §§13–52
  hash/          BLAKE2b-256 content addressing
  ir/            shared IR wire envelopes
  laws/          rewrite law catalog
  link/          deterministic linker
  lsp/           LSP server
  pass/          pass framework and certificate interfaces
  passes/        530-pass inventory, registry, and generator (passes.json)
  presburger/    Fourier–Motzkin + Farkas + Omega-test solver
  query/         content-addressed query engine and CAS
  solver/        out-of-process Z3/cvc5 SMT-LIB2 client
  stdlib/        embedded stdlib indexer
  syntax/        lexer, Pratt parser, CST, layout, hygienic macros, formatter
  toolkit/       CLI framework, JSON diagnostics, 55-tool dispatch
  verify/        test suites, freestanding x86-64 emulator, eBPF VM, perf/A-B gates, conformance audit, release bundler
  vg/            value-graph translation validator
pkg/api/         embedding API for agent tooling
pkg/hash/        BLAKE2b, canonical CBOR, Merkle helpers
pkg/manifest/    artifact manifest and independent verifier
std/             82 embedded HILANG standard library modules (*.hi)
benchmarks/      matched HILANG, C, and Rust benchmark kernels
testdata/        corpora, cross-target programs, fuzz seeds
```

### 9.2 Pinned libraries (pure Go, zero cgo)

Per `docs/spec/choices.md` C4, the compiler builds with `CGO_ENABLED=0` for static, reproducible Go binaries:

| Purpose | Module | Notes |
|---|---|---|
| Build DSL | `go.starlark.net` | deterministic Starlark evaluator for `BUILD.hi` |
| Compression | `github.com/klauspost/compress` | pure-Go zstd for CAS blobs |
| Disassembly | `golang.org/x/arch` | machine-code decoding in backend validator |
| Remote execution | `github.com/bazelbuild/remote-apis`, `google.golang.org/grpc`, `google.golang.org/protobuf`, `google.golang.org/genproto/googleapis/bytestream` | Bazel REAPI v2 clients & server |
| OS / sandboxing | `golang.org/x/sys` | Linux namespaces, seccomp, ptrace |
| ELF/DWARF/hashing/logs | `debug/elf`, `debug/dwarf`, `crypto/sha256`, `log/slog` | Go standard library |

External tools (`z3`, `cvc5`, `llc`/`ld.lld`) are invoked as subprocesses rather than linked via cgo.

### 9.3 Conventions

- All hashes are BLAKE2b-256; all canonical serialization is CBOR with deterministic map ordering.
- Compiler hot paths use arenas and `sync.Pool`; no avoidable allocation.
- No map iteration without sorting before hashing or emitting.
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
| 14 | Full verification/performance gates, reliability grades in manifest, self-hosting | release manifests validate; compiler builds itself |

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
$ hic --target x86_64-unknown-linux-gnu --emit=elf --opt=4 --solver=both -o tool search.hi
checked  18 obligations (z3:18 cvc5:18 agreement:18)
erased   4 proofs, 0 runtime bytes
passes   530/530 validated
```

### 12.4 Definition of fully implemented

HILANG is fully implemented when:

1. All 530 named passes (20 frontend + 510 mid-end/post-link) are implemented and produce checked validation certificates; until then the manifest records each unimplemented pass as declined.
2. All nine target triples produce runnable binaries.
3. Every acceptance test in §10 passes.
4. `himanifest verify` succeeds on every released binary.
5. No emitted binary contains GC, RC, write barriers, finalizers, or safepoints.
6. Two byte-identical rebuilds reproduce identical hashes.
7. All 55 tool binaries exist and satisfy the CLI contract in §7.1.
8. All 15 delivery phases (§10, phases 0–14) pass their gates.
9. All 15 axioms (§0.5) are enforced; no legacy or compatibility path exists.
10. Every adopted research result incorporated by §0.6 is realized in §2.6–2.11 or §8.6.

## Appendix A — Pass catalog incorporation

The authoritative pass list is the union of (a) `docs/spec/implementation.md` §4.3 rows of the form `| F<n> | \`name\` | … |` and (b) rows in §4.4 and §§13–52 whose first column is a backtick-quoted pass name. The compiler MUST:

1. Generate `passes.json` by parsing those tables (canonical JSON, sorted by name): `go generate ./internal/passes` writes `internal/passes/passes.json`, which the registry embeds, and `docs/reference/pass-classification.md`; a test re-parses the document and requires both to be current.
2. Verify the count: 20 frontend passes + 510 mid-end/post-link passes = **530** total.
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
| `std::prelude` | opens `bool nat int option result eq ord list fin vect io` |
| `std::bool`, `std::nat`, `std::int` | connectives; `pred monus minNat maxNat isEven`; `abs signum minInt maxInt clamp` with result refinements; semiring/ring/order laws as theorems |
| `std::option`, `std::result` | `Option a`, `Result e a` and their combinators |
| `std::eq`, `std::ord` | classes `Eq` (default `ne`) and `Ord extends Eq` (defaults `lt ge gt`); instances for Int, Nat, Bool; `maxOf minOf`; order laws |
| `std::list` | `List a`: `length map filter foldl foldr append reverse head sum anyOf allOf elem insertSorted sort take dropFirst replicate compose occurrences isSorted`; `Eq (List a)`; laws `append_nil append_assoc length_append`, `map_fusion` (an `@[law]` the optimizer applies), `sort_permutes sort_sorted` |
| `std::fin`, `std::vect` | `Fin n`; `Vect n a`: `vhead vtail` (non-empty by type) `vmap vsum vtoList` |
| `std::array`, `std::string`, `std::stream` | element-typed arrays `Array a` (`replicate zeros size at update`, Int sums), bounds-checked; UTF-8 byte strings; generator streams (`Gen s`, `takeGen nth from`) |
| `std::effects` | effects `State Exn Counter Trace Atom Contract AgentAction` and handlers `runState runCounter catchExn ignoreTrace degradeContract allowActions` |
| `std::io` | the native effect `Io` (`write writeInt read readAll`); its default handler at the entry makes direct system calls through a static standard-output buffer (choices.md C12). The class `Display a` (`display : Int -> a -> () ! {Io}`) with instances for String, Int, Nat, Bool and `List a`; `print println eprint eprintln` take any `Display` value and are specialised to its instance (no dictionary, no indirect call). Functions: `print println eprint eprintln readStdin readAllStdin` |
| `std::math` | classes `Semigroup Monoid Group Ring` with Int instances and their laws; `mpower power gcd isqrt` (`isqrt n * isqrt n ≤ n` proved); `power_zero`, `power_one`, `gcd_zero_*` |
| `std::verify` | e-graph laws (`law add_zero` …) the optimizer uses in a program importing the module; lemmas for proofs |
| `std::platform` | popcount/clz/ctz, atomics, float conversions and square root over the target intrinsics |
| `std::persistent` | persistent maps (path-copying search trees); laws `lookup_insert insert_insert`; the measured family `Persistent DS M` with class `Measured` (instances `sizeMeasured totalMeasured`, monoid laws), smart constructor `bin`, `pinsert plookup pmeasure`; effect `Persist` (update histories the §34.3 checks read) |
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

Every module outside the library opens `std::prelude` implicitly; the module attribute `@[no_prelude]` opts out (bootstrap and freestanding code). `@[open] import p` makes the names of `p` (and of what it opened) usable unqualified, below the module's own declarations and the builtins; a short name two opened modules both define must be qualified. A module keeps only the library declarations it reaches (by reference, instance resolution or a proof's citation), so a program that uses nothing from the library elaborates to exactly the CORE — and the binary — it would without it. Imported declarations, the library's included, are linked under their qualified names and re-certified with the importing module, so its manifest carries their certificates. Operations are resolved by name across a program: a program that imports `std::effects` or `std::session` does not declare operations of the same names.

## Appendix C — Coverage matrix for core sections

| `IMPLEMENTATION.md` section | Specification section |
|---|---|
| §0–§1 goals/axioms | §0, §2.6, §4.5 |
| §2 research foundation | §0.6, §2.6–2.11, §8.6 |
| §3 language spec | §1, §2 |
| §4 compiler architecture | §4 |
| §5 targets/ELF | §5 |
| §6 toolchain | §7 |
| §7 Go plan | §9 |
| §8 verification | §8 |
| §9–§10 phases/risks | §10, §11 |
| §A–§F appendices | §12 |
| §§13–52 research addenda | §8.6, Appendix A, Appendix B |
| §11 2026 state-of-the-art addendum | §0.6, §1.3, §2.6–2.11, §4.5, §8.6 |
| §12 requirement coverage audit | Appendix C, §12.4 |

**End of specification.**
