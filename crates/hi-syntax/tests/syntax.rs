//! Comprehensive unit and integration tests for `hi-syntax`:
//! NFC normalization, lexer, offside layout, all CST productions, error recovery,
//! formatter idempotence, structural equality, hygienic macro expansion, and CST codec.

use hi_base::{FastHashMap, Mult, Span};
use hi_hash::Hash;
use hi_syntax::{
    CST_MAGIC, CodecError, Decl, DeclKind, ExprKind, File, FormulaKind, GradeKind,
    KEYWORDS, LitKind, PatternKind, Rights, RowKind, SessionKind, SyntaxError, TokenKind,
    TypeKind, content_hash, decode, encode, expand, format, format_binders, format_inline,
    format_type, is_keyword, keywords, lex, lex_recover, line_column, module_macros, normalize,
    parse, parse_recover, tree_diff,
};
use proptest::prelude::*;

fn must_parse(src: &str) -> File {
    parse(src.as_bytes(), Hash::bytes(src.as_bytes()))
        .unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"))
}

fn decl_named<'a>(f: &'a File, name: &str) -> &'a Decl {
    f.decls
        .iter()
        .find(|d| d.name == name)
        .unwrap_or_else(|| panic!("no declaration named {name:?}"))
}

#[test]
fn syntax_error_is_compact_8_bytes() {
    assert_eq!(size_of::<SyntaxError>(), size_of::<usize>());
}

#[test]
fn keywords_are_sorted_unique_and_complete() {
    let kws = keywords();
    assert_eq!(kws.len(), KEYWORDS.len());
    for pair in kws.windows(2) {
        assert!(pair[0] < pair[1], "keywords not sorted: {pair:?}");
    }
    for &kw in kws {
        assert!(is_keyword(kw), "is_keyword({kw:?}) must be true");
    }
    for non_kw in [
        "structure",
        "class",
        "mutual",
        "end",
        "extends",
        "throw",
        "ω",
        "μ",
        "foo",
    ] {
        assert!(
            !is_keyword(non_kw),
            "contextual keyword / ident {non_kw:?} must not be reserved"
        );
    }
}

#[test]
fn normalization_ascii_unicode_and_invalid_utf8() {
    for (src, want) in [
        ("module example", "module example"),
        ("cafe\u{0301}", "café"),
        ("// ASCII \u{1100}\u{1161}\u{11a8} e\u{0301}\n", "// ASCII 각 é\n"),
        ("∀ x : Int, x ≤ x + 1", "∀ x : Int, x ≤ x + 1"),
    ] {
        let got = normalize(src.as_bytes()).expect("normalize ok");
        assert_eq!(std::str::from_utf8(&got).unwrap(), want);
    }
    let bad = b"module ok\n  fn \xFF\xFE : Int = 0\n";
    let err = normalize(bad).expect_err("invalid UTF-8 must fail");
    assert_eq!(err.line, 2);
    assert_eq!(err.column, 6);
    assert!(err.message.contains("invalid UTF-8"));
}

#[test]
fn lexer_symbol_precedence_unicode_and_floats() {
    let src = ":::==> -> || | ** * && & << < ≠ ≤ ≥ ≡ ∈ ∉ ∧ ∨ ¬ ∀ ∃ λ Π Σ ⊢ ⇒ ▹ ⌈ ⌉ ← → ∅ ⊕";
    let toks = lex(src.as_bytes(), Hash::bytes(src.as_bytes())).expect("lex ok");
    let syms: Vec<&str> = toks
        .iter()
        .filter(|t| t.kind == TokenKind::Symbol)
        .map(|t| t.text.as_str())
        .collect();
    assert_eq!(
        syms,
        vec![
            "::", ":=", "=>", "->", "||", "|", "**", "*", "&&", "&", "<<", "<", "≠", "≤", "≥", "≡",
            "∈", "∉", "∧", "∨", "¬", "∀", "∃", "λ", "Π", "Σ", "⊢", "⇒", "▹", "⌈", "⌉", "←", "→",
            "∅", "⊕"
        ]
    );

    // Float literals vs tuple/positional field projections (`t.2.2`).
    let num_src = "0xFF 0b1010 42 3.14 1.5e-3 t.2.2";
    let ntoks = lex(num_src.as_bytes(), Hash::bytes(num_src.as_bytes())).expect("lex numbers");
    let kinds: Vec<(TokenKind, &str)> = ntoks
        .iter()
        .filter(|t| t.kind != TokenKind::Newline)
        .map(|t| (t.kind, t.text.as_str()))
        .collect();
    assert_eq!(
        kinds,
        vec![
            (TokenKind::Int, "0xFF"),
            (TokenKind::Int, "0b1010"),
            (TokenKind::Int, "42"),
            (TokenKind::Float, "3.14"),
            (TokenKind::Float, "1.5e-3"),
            (TokenKind::Ident, "t"),
            (TokenKind::Symbol, "."),
            (TokenKind::Int, "2"),
            (TokenKind::Symbol, "."),
            (TokenKind::Int, "2"),
        ]
    );
}

#[test]
fn lexer_quoted_strings_chars_surrogate_pairs_and_nested_comments() {
    let src = "cafe\u{0301} \"cafe\u{0301}\" \"prefix \\uD83D\\uDE00 suffix\" 'é' /* outer /* inner */ end */";
    let toks = lex(src.as_bytes(), Hash::bytes(src.as_bytes())).expect("lex ok");
    let text: Vec<&str> = toks
        .iter()
        .filter(|t| t.kind != TokenKind::Newline)
        .map(|t| t.text.as_str())
        .collect();
    assert_eq!(
        text,
        vec!["café", "café", "prefix 😀 suffix", "é", " outer /* inner */ end "]
    );
}

#[test]
fn qualified_identifier_keeps_rune_columns_and_byte_spans() {
    let src = "a::δ٢::cafe\u{0301}!? x::9";
    let normalized = "a::δ٢::café!? x::9";
    let file = Hash::bytes(src.as_bytes());
    let toks = lex(src.as_bytes(), file).expect("lex ok");
    let want = [
        (TokenKind::QIdent, "a::δ٢::café!?", 1usize),
        (TokenKind::Ident, "x", 15),
        (TokenKind::Symbol, "::", 16),
        (TokenKind::Int, "9", 18),
    ];
    assert_eq!(toks.len(), want.len() + 1);
    assert_eq!(toks[want.len()].kind, TokenKind::Newline);
    for (tok, (k, txt, col)) in toks.iter().zip(want.iter()) {
        assert_eq!(tok.kind, *k);
        assert_eq!(tok.text, *txt);
        assert_eq!(tok.line, 1);
        assert_eq!(tok.column, *col);
        assert_eq!(tok.span.file, file);
        assert_eq!(
            &normalized[tok.span.lo as usize..tok.span.hi as usize],
            *txt
        );
    }
}

#[test]
fn lexer_reports_every_error_in_source_order() {
    let cases: &[(&str, &[(&str, usize)])] = &[
        (")", &[("unmatched closing delimiter )", 0)]),
        (
            ") $",
            &[
                ("unmatched closing delimiter )", 0),
                ("unexpected character \"$\"", 2),
            ],
        ),
        ("(]", &[("closing delimiter ] does not match ( at 1:1", 1)]),
        ("f (x", &[("unclosed delimiter (", 2)]),
        (
            "data D where\nX : D",
            &[("expected an indented block after 'where'", 13)],
        ),
        (
            "module m where\nfn $ \"open\nx",
            &[
                ("unexpected character \"$\"", 18),
                ("unterminated literal", 20),
            ],
        ),
    ];
    for &(src, want) in cases {
        let (_, errs) = lex_recover(src.as_bytes(), Hash::bytes(src.as_bytes())).expect("utf8 ok");
        assert_eq!(errs.len(), want.len(), "lex({src:?}) -> {errs}");
        for (got, &(msg, off)) in errs.iter().zip(want.iter()) {
            assert_eq!(got.message, msg, "lex({src:?})");
            assert_eq!(got.offset, off, "lex({src:?})");
        }
    }
}

#[test]
fn keyword_text_in_string_literal() {
    for w in ["drop", "match", "let", "-", "with"] {
        let src = format!("module t where\n  total fn r : String = \"{w}\"\n");
        let f = must_parse(&src);
        let body = decl_named(&f, "r").body.as_ref().expect("body");
        assert_eq!(body.kind, ExprKind::Lit);
        assert_eq!(body.lit, LitKind::String);
        assert_eq!(body.text, w);
    }
}

#[test]
fn spec_example_parses_and_roundtrips() {
    let src = r#"module example::search where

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
"#;
    let f = must_parse(src);
    let vect = decl_named(&f, "Vect");
    assert_eq!(vect.binders.len(), 2);
    assert_eq!(vect.ctors.len(), 2);
    assert_eq!(vect.ctors[0].ty.args[0].kind, TypeKind::Lit);
    assert_eq!(vect.ctors[0].ty.args[0].name, "0");

    let find = decl_named(&f, "find");
    assert_eq!(find.binders[0].ty.as_ref().unwrap().kind, TypeKind::Mult);
    assert_eq!(find.binders[0].ty.as_ref().unwrap().mult, Mult::Linear);
    assert_eq!(find.binders[1].ty.as_ref().unwrap().mult, Mult::Unrestricted);
    assert_eq!(find.result.as_ref().unwrap().kind, TypeKind::Computation);

    let formatted = format(&f);
    let reparsed = must_parse(&formatted);
    assert_eq!(tree_diff(&f, &reparsed), None);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn lambda_unicode_and_ascii_parse() {
    let f = must_parse("module t where\n  fn f : Int -> Int = λ (x : Int) => x + 1\n");
    let body = decl_named(&f, "f").body.as_ref().unwrap();
    assert_eq!(body.kind, ExprKind::Lambda);
    assert_eq!(body.binders.len(), 1);
    assert_eq!(body.binders[0].name, "x");
}

#[test]
fn match_arms_and_misaligned_arm_error() {
    let cases: &[(&str, &[usize])] = &[
        ("(match n with | 0 => 1 | x => x)", &[2]),
        ("match n with | 0 => 1 | x => x", &[2]),
        ("match n with | 0 => (a | b) | x => x", &[2]),
        (
            "match a with\n        | 0 => match b with\n            | 1 => 2\n            | _ => 3\n        | _ => 4",
            &[2, 2],
        ),
        (
            "match a with\n        | 0 => match b with | 1 => 2 | _ => 3\n        | _ => 4",
            &[2, 2],
        ),
    ];
    for &(expr, arms) in cases {
        let src = format!("module t where\n  fn f (n : Int) (a : Int) (b : Int) : Int\n    = {expr}\n  fn g : Int = 0\n");
        let f = must_parse(&src);
        let mut cur = decl_named(&f, "f").body.as_ref().unwrap();
        for &want in arms {
            assert_eq!(cur.kind, ExprKind::Match);
            assert_eq!(cur.cases.len(), want);
            cur = &cur.cases[0].body;
        }
        assert_eq!(f.decls.len(), 2);
    }

    let bad = "module t where\n  fn f (n : Int) : Int\n    = match n with\n      | 0 => 1\n        | _ => 2\n";
    let errs = parse(bad.as_bytes(), Hash::bytes(bad.as_bytes())).unwrap_err();
    assert_eq!(errs.len(), 1);
    assert_eq!(errs.as_slice()[0].message, "match arm is not aligned with the first arm");
    assert_eq!(errs.as_slice()[0].line, 5);
}

#[test]
fn blocks_wildcards_empty_row_and_wrapping_ops() {
    let f = must_parse(
        "module t where\n  fn f (n : Int) : Int ! ∅\n    = match n with\n      | _ => _x\n",
    );
    let d = decl_named(&f, "f");
    assert_eq!(d.result.as_ref().unwrap().row.as_ref().unwrap().kind, RowKind::Empty);
    let arm = &d.body.as_ref().unwrap().cases[0];
    assert_eq!(arm.patterns[0].kind, PatternKind::Wildcard);

    let bad_blk = "module t where\n  fn f : Int\n    =\n      let a = 1\n";
    let errs = parse(bad_blk.as_bytes(), Hash::bytes(bad_blk.as_bytes())).unwrap_err();
    assert_eq!(errs.len(), 1);
    assert_eq!(errs.as_slice()[0].message, "a block must end with an expression");

    let wrap = must_parse(
        "module t where\n  fn f (a : Int) (b : Int) : Int = a +% b *% a -% b * 2\n",
    );
    let e = decl_named(&wrap, "f").body.as_ref().unwrap();
    assert_eq!(e.kind, ExprKind::Op);
    assert_eq!(e.name, "-%");
    assert_eq!(e.fn_expr.as_ref().unwrap().name, "+%");
    assert_eq!(e.fn_expr.as_ref().unwrap().args[0].name, "*%");
    assert_eq!(e.args[0].name, "*");
}

#[test]
fn parse_recovers_and_reports_every_error() {
    let src = "module m where\n  fn a : Int = 1 + * 2\n  fn b : Int = 2\n  fn c : Int = match 1 with 0 => 1\n  fn d : Int = 4\n";
    let out = parse_recover(src.as_bytes(), Hash::bytes(src.as_bytes())).expect("utf8 ok");
    assert_eq!(out.errors.len(), 2);
    assert_eq!(out.errors.as_slice()[0].line, 2);
    assert_eq!(out.errors.as_slice()[0].column, 20);
    assert_eq!(out.errors.as_slice()[1].line, 4);
    assert_eq!(out.errors.as_slice()[1].column, 29);
    let s = out.errors.as_slice()[1].span;
    assert_eq!(&out.file.source[s.lo as usize..s.hi as usize], b"0");
    assert_eq!(out.file.decls.len(), 2);
    assert_eq!(out.file.decls[0].name, "b");
    assert_eq!(out.file.decls[1].name, "d");
}

#[test]
fn unknown_declaration_start_recovers() {
    for text in [
        "let u = 1 in u",
        "region r",
        "target t",
        "feature f { a : Int }",
        "synthesize f (x : Int) : Int = x",
        "u = 1",
        "\"fn\"",
        "end",
    ] {
        let src = format!("module t where\n  {text}\n  fn g : Int = 1\n");
        let out = parse_recover(src.as_bytes(), Hash::bytes(src.as_bytes())).expect("utf8 ok");
        assert_eq!(out.errors.len(), 1, "{text}");
        assert_eq!(out.errors.as_slice()[0].line, 2, "{text}");
        assert_eq!(out.errors.as_slice()[0].column, 3, "{text}");
        assert!(out.errors.as_slice()[0].expected.iter().any(|s| s == "fn"));
        assert!(out.errors.as_slice()[0].expected.iter().any(|s| s == "structure"));
        assert_eq!(out.file.decls.len(), 1);
        assert_eq!(out.file.decls[0].name, "g");
    }
}

#[test]
fn formula_trees_floats_and_chained_comparison_rejection() {
    let f = must_parse(
        "module t where\n  fn f (xs : Arr) (n : {v : Int | 0 ≤ v ∧ len(xs) > v + 1 ⇒ ¬ p v}) : Int\n    requires ∀ i < n, at xs i ≥ 0 && n ≠ 3\n    = n\n",
    );
    let d = decl_named(&f, "f");
    let ref_pred = d.binders[1].ty.as_ref().unwrap().pred.as_ref().unwrap();
    assert_eq!(ref_pred.kind, FormulaKind::Binary);
    assert_eq!(ref_pred.op, "⇒");
    let q = d.contracts[0].pred.as_ref().unwrap();
    assert_eq!(q.to_string(), "∀ i < n, at(xs, i) ≥ 0 ∧ n ≠ 3");

    let bad = "module t where\n  fn f (n : Int) : Int\n    requires 0 < n < 3\n    = n\n";
    assert!(parse(bad.as_bytes(), Hash::bytes(bad.as_bytes())).is_err());

    let flt = must_parse(
        "module t where\n  fn f (x : {v : Float | 0.0 ≤ v ∧ v ≤ 1.5e3}) : Float\n    requires -0.5 < x\n    = x\n",
    );
    let d2 = decl_named(&flt, "f");
    let p1 = d2.binders[0].ty.as_ref().unwrap().pred.as_ref().unwrap();
    let p2 = d2.contracts[0].pred.as_ref().unwrap();
    assert_eq!(format!("{p1}; {p2}"), "0.0 ≤ v ∧ v ≤ 1.5e3; -0.5 < x");
}

#[test]
fn capabilities_sessions_grades_and_all_contracts() {
    let src = r#"module t where
  protocol P {
    a : b!Int.b⊕{ok: end, fail: μX.b?Bool.X};
    b : a?Int.a&{ok: end, fail: μX.a!Bool.X}
  }
  fn c (x : cap<File(0), R|W, iso>) (y : cap<Mem, 0, tag>) (z : sess a) : Int [1 + 2 * n - min(k, max(0, ω)) + ⌈log₂(n)⌉]
    requires x = x, ensures true
    allocation ≤ 16
    stack ≤ 1 + ⌈log₂(n)⌉
    flow { secret -> public }
    constant_time(x)
    proof_budget 1000
    solver smt
    no_race
    no_syscall
    no_alloc
    decreasing_by { simp; omega }
    = revise(x, cap<File(0), R, val>)
"#;
    let f = must_parse(src);
    let p = decl_named(&f, "P");
    assert_eq!(p.kind, DeclKind::Protocol);
    assert_eq!(p.fields.len(), 2);
    assert_eq!(p.fields[0].session.as_ref().unwrap().kind, SessionKind::Send);

    let c = decl_named(&f, "c");
    let cap = c.binders[0].ty.as_ref().unwrap().cap.as_ref().unwrap();
    assert_eq!(cap.resource, "File");
    assert_eq!(cap.rights, Rights::READ.union(Rights::WRITE));
    assert_eq!(cap.role, "iso");
    assert_eq!(c.binders[2].ty.as_ref().unwrap().kind, TypeKind::Sess);
    assert_eq!(c.result.as_ref().unwrap().kind, TypeKind::Graded);
    assert_eq!(
        c.result.as_ref().unwrap().grade.as_ref().unwrap().kind,
        GradeKind::Add
    );
    assert_eq!(c.contracts.len(), 12);

    let out = format(&f);
    let back = must_parse(&out);
    assert_eq!(tree_diff(&f, &back), None);
    assert_eq!(format(&back), out);
}

#[test]
fn products_implicit_mult_forall_sorts_and_type_args() {
    let f = must_parse("module t::p where\n  fn f (p : Int ** Bool ** Int) : (n : Nat) ** Int = p\n");
    let d = decl_named(&f, "f");
    let ty = d.binders[0].ty.as_ref().unwrap();
    assert_eq!(ty.kind, TypeKind::Sigma);
    assert_eq!(ty.result.as_ref().unwrap().kind, TypeKind::Sigma);
    assert!(parse(b"module t where\n  fn f (p : (Int, Int)) : Int = 0\n", Hash::ZERO).is_err());

    let msrc = "module t::m where\n    fn f {0 n : Nat} {1 x : T} {ω y : T} {z : Nat} (ω a : Int) (b : Int) : Int\n        = a\n    fn g (h : {0 n : Nat} -> Int) : Int\n        = 0\n";
    let mf = must_parse(msrc);
    assert_eq!(format(&mf), msrc);

    let fsrc = "module t where\n  fn apply (f : ∀ a (n : Nat). a -> a) : Int = f @Int @1 (g @(List Int) 2)\n  fn up : Type 2 = Type 1\n  fn s : Type = id (Type 1) SProp\n  @[inline]\n  fn h : Int = 0\n";
    let ff = must_parse(fsrc);
    let apply = decl_named(&ff, "apply");
    assert_eq!(apply.binders[0].ty.as_ref().unwrap().kind, TypeKind::Forall);
    let out = format(&ff);
    assert!(out.contains("(f : ∀ a (n : Nat). a -> a)"));
    assert!(out.contains("f @Int @1 (g @(List Int) 2)"));
    assert!(out.contains("id (Type 1) SProp"));
    assert_eq!(tree_diff(&ff, &must_parse(&out)), None);
    assert_eq!(format(&must_parse(&out)), out);
}

#[test]
fn formatter_preserves_comments_precedence_and_trailing_comments() {
    let src = "/* header */\nmodule t where\n\n  /// Negates a sum.\n  //! uses ring laws\n  total fn neg (a : Int) (b : Int) : Int // trailing\n    = -(a + b) - -a\n\n  // before match\n  total fn pick (n : Int) : Int\n    = match n with\n      // first arm\n      | 0 => 1 /* inline */\n      | _ => n\n";
    let want = "/* header */\nmodule t where\n\n    /// Negates a sum.\n    //! uses ring laws\n    total fn neg (a : Int) (b : Int) : Int // trailing\n        = -(a + b) - -a\n\n    // before match\n    total fn pick (n : Int) : Int\n        = match n with\n            // first arm\n            | 0 => 1 /* inline */\n            | _ => n\n";
    let f = must_parse(src);
    let got = format(&f);
    assert_eq!(got, want);
    assert_eq!(format(&must_parse(&got)), want);

    let split = must_parse(
        "module t where\n  total fn h (p : Pair Int // a\n                        Bool) // b\n    : Int = 0\n",
    );
    let out = format(&split);
    let back = must_parse(&out);
    assert_eq!(back.comments.len(), 2);
    assert_eq!(back.comments[0].text, " a");
    assert_eq!(back.comments[1].text, " b");
}

#[test]
fn phase2_structures_classes_instances_mutual_records() {
    let src = r#"module t where
  structure Point (a : Type) where
    x : a
    y : a

  class Eq (a : Type) where
    eq : a -> a -> Bool
    @[law] theorem refl_eq (x : a) : eq x x = true

  class Ord (a : Type) extends Eq a, Show a where
    le : a -> a -> Bool
    lt : a -> a -> Bool
    lt x y = le x y

  /// Equality on Int.
  instance eqInt : Eq Int where
    eq x y = x ≡ y
    theorem refl_eq := by { simp }

  theorem term_proof (x : Int) : x = x := refl

  instance {a : Type} [e : Eq a] : Eq (Point a) where
    eq p q =
      let same = eq p.x q.x
      same

  mutual
    total fn even (n : Nat) : Bool
      = if n = 0 then true else odd (n - 1)
    // odd is defined with even
    total fn odd (n : Nat) : Bool
      = if n = 0 then false else even (n - 1)
  end

  fn origin : Point Int = { x := 0, y := (f 1).2 }
  fn mk : Point Int = Point.mk 1 2
  fn sum (p : Point Int) : Int = p.x + p.1 + g p.y
"#;
    let f = must_parse(src);
    assert_eq!(decl_named(&f, "Point").kind, DeclKind::Structure);
    assert_eq!(decl_named(&f, "Eq").where_decls.len(), 1);
    assert_eq!(decl_named(&f, "Ord").extends.len(), 2);
    assert_eq!(decl_named(&f, "Ord").clauses.len(), 1);
    assert_eq!(decl_named(&f, "eqInt").docs.len(), 1);
    assert_eq!(decl_named(&f, "eqInt").where_decls.len(), 1);

    let out = format(&f);
    let g = must_parse(&out);
    assert_eq!(tree_diff(&f, &g), None);
    assert_eq!(format(&g), out);

    assert!(
        parse(b"module t where\n  mutual\n    fn a : Int = 1\n", Hash::ZERO)
            .unwrap_err()
            .to_string()
            .contains("\"end\"")
    );
}

#[test]
fn hygienic_macro_expansion_all_cases() {
    // 1. Kohlbecker hygiene: template `let tmp = ...` does not capture argument `tmp`.
    let mut f = must_parse(
        "module t where\n  macro swap_add (x : Expr) (y : Int) = quote { let tmp = unquote x + y in tmp + y }\n  fn f (tmp : Int) : Int = swap_add tmp (tmp + 1)\n",
    );
    expand(&mut f, &FastHashMap::default()).expect("expand ok");
    assert_eq!(f.decls.len(), 1); // macro decl removed
    let body = decl_named(&f, "f").body.as_ref().unwrap();
    // Outer let binds value parameter `y%1 = ((tmp + 1) as Int)`.
    assert_eq!(body.kind, ExprKind::Let);
    assert_eq!(body.name, "y%1");
    assert_eq!(body.value.as_ref().unwrap().kind, ExprKind::As);
    // Inner let renames template's `tmp` to `tmp%1`, leaving arg `tmp` intact!
    let inner = body.body.as_ref().unwrap();
    assert_eq!(inner.kind, ExprKind::Let);
    assert_eq!(inner.name, "tmp%1");
    let rhs = inner.value.as_ref().unwrap();
    assert_eq!(rhs.fn_expr.as_ref().unwrap().name, "tmp");
    assert_eq!(rhs.args[0].name, "y%1");

    // 2. Arity error preserves exact span of use site.
    let mut bad_arity = must_parse(
        "module t where\n  macro twice (x : Expr) = quote { unquote x + unquote x }\n  fn f : Int\n    = twice 1 2\n",
    );
    let err = expand(&mut bad_arity, &FastHashMap::default()).unwrap_err();
    assert_eq!(err.line, 4);
    assert_eq!(err.column, 7);
    assert_eq!(
        &bad_arity.source[err.span.lo as usize..err.span.hi as usize],
        b"twice 1 2"
    );

    // 3. Imported macro qualifies references to its own module; local macro shadows imported.
    let lib = must_parse(
        "module util::m where\n  fn helper (x : Int) : Int = x\n  macro twice (e : Expr) = helper e + helper e\n",
    );
    let mut imported = FastHashMap::default();
    for m in module_macros(&lib) {
        imported.insert(format!("U::{}", m.decl.name), m.clone());
        imported.insert(m.decl.name.clone(), m);
    }
    let mut app = must_parse("module app where\n  fn g (helper : Int) : Int = U::twice helper\n");
    expand(&mut app, &imported).expect("imported expand ok");
    let b = app.decls[0].body.as_ref().unwrap();
    assert_eq!(b.kind, ExprKind::Op);
    assert_eq!(
        b.fn_expr.as_ref().unwrap().fn_expr.as_ref().unwrap().name,
        "util::m::helper"
    );
    assert_eq!(b.fn_expr.as_ref().unwrap().args[0].name, "helper");

    let mut shadowed =
        must_parse("module app where\n  macro twice (e : Expr) = e\n  fn g : Int = twice 3\n");
    expand(&mut shadowed, &imported).expect("shadowed expand ok");
    assert_eq!(shadowed.decls[0].body.as_ref().unwrap().kind, ExprKind::Lit);

    // 4. Free identifier capture rejection.
    let mut cap = must_parse(
        "module t where\n  macro use_ext = ext + 1\n  fn g (ext : Int) : Int = use_ext\n",
    );
    let cap_err = expand(&mut cap, &FastHashMap::default()).unwrap_err();
    assert!(cap_err.message.contains("would be captured"));

    // 5. Recursive macro hits depth limit 64.
    let mut rec = must_parse("module t where\n  macro loop = loop\n  fn g : Int = loop\n");
    let rec_err = expand(&mut rec, &FastHashMap::default()).unwrap_err();
    assert!(rec_err.message.contains("exceeds depth 64"));

    // 6. Nested quote rejection & duplicate macro rejection.
    let mut nq = must_parse(
        "module t where\n  macro bad (x : Expr) = quote { quote { unquote x } }\n  fn g : Int = bad 1\n",
    );
    assert!(expand(&mut nq, &FastHashMap::default()).unwrap_err().message.contains("nested quote"));

    let mut dup = must_parse(
        "module t where\n  macro m = 1\n  macro m = 2\n  fn g : Int = m\n",
    );
    assert!(expand(&mut dup, &FastHashMap::default()).unwrap_err().message.contains("declared twice"));
}

#[test]
fn cst_codec_roundtrip_hash_and_header_validation() {
    let src = "module example where\n  total fn show : String = \"a<&>λ\"\n";
    let mut f = must_parse(src);
    let h = Hash::bytes(src.as_bytes());
    f.spans.push(Span::new(Hash::ZERO, 1, 2));

    let bytes = encode(&f).expect("encode ok");
    assert!(bytes.starts_with(CST_MAGIC));
    let digest = content_hash(&f).expect("content_hash ok");
    assert_eq!(digest, Hash::bytes(&bytes));

    let decoded = decode(&bytes, h).expect("decode ok");
    assert_eq!(tree_diff(&f, &decoded), None);
    assert_eq!(decoded.file_hash, h);
    assert_eq!(decoded.spans.last().unwrap().file, h);

    assert!(matches!(
        decode(b"BADMAGIC{}", h),
        Err(CodecError::InvalidHeader)
    ));
}

#[test]
fn angle_bracket_domain_types_and_structured_flow_clauses() {
    let src = r#"module t where
  fn domain_types
      (b : Bitemporal<Int, Nat, Nat>)
      (c : Compressed<Int, Delta>)
      (q1 : Quantized<Int, 8, Saturating, err ≤ 1>)
      (q2 : Quantized<Int, 4, Affine, (x > 0) ∧ x ≤ 15>)
      (p : Persistent<MapDS, Size>)
      (s : Stream<Int, Nat, Bool>)
      (a : Array<Int>)
      : Int ** Bool
    flow { secret : Secret ⇒ result.1 : Public }
    = (0, true)

  fn short_flow (secret : Int) : Int
    flow { secret -> public }
    = 0
"#;
    let f = must_parse(src);
    let d = decl_named(&f, "domain_types");
    assert_eq!(d.binders.len(), 7);

    let b_ty = d.binders[0].ty.as_ref().unwrap();
    assert_eq!(b_ty.kind, TypeKind::App);
    assert_eq!(b_ty.name, "Bitemporal");
    assert_eq!(b_ty.args.len(), 3);

    let c_ty = d.binders[1].ty.as_ref().unwrap();
    assert_eq!(c_ty.kind, TypeKind::App);
    assert_eq!(c_ty.name, "Compressed");
    assert_eq!(c_ty.args.len(), 2);

    let q1_ty = d.binders[2].ty.as_ref().unwrap();
    assert_eq!(q1_ty.kind, TypeKind::App);
    assert_eq!(q1_ty.name, "Quantized");
    assert_eq!(q1_ty.args.len(), 3);
    let q1_pred = q1_ty.pred.as_ref().expect("Quantized 4th formula arg");
    assert_eq!(q1_pred.to_string(), "err ≤ 1");

    let q2_ty = d.binders[3].ty.as_ref().unwrap();
    assert_eq!(q2_ty.kind, TypeKind::App);
    assert_eq!(q2_ty.name, "Quantized");
    assert_eq!(q2_ty.args.len(), 3);
    assert_eq!(q2_ty.pred.as_ref().unwrap().to_string(), "x > 0 ∧ x ≤ 15");

    let p_ty = d.binders[4].ty.as_ref().unwrap();
    assert_eq!(p_ty.kind, TypeKind::App);
    assert_eq!(p_ty.name, "Persistent");
    assert_eq!(p_ty.args.len(), 2);

    // Structured flow clause with exact token spans and preserved `text` / `values`.
    assert_eq!(d.contracts.len(), 1);
    let fc = d.contracts[0].flow.as_ref().expect("structured flow clause");
    assert_eq!(fc.source, "secret");
    assert_eq!(fc.source_label, "Secret");
    assert_eq!(fc.arrow, "⇒");
    assert_eq!(fc.sink, "result.1");
    assert_eq!(fc.sink_label, "Public");
    assert!(fc.source_span.lo < fc.source_span.hi);
    assert!(fc.arrow_span.lo < fc.arrow_span.hi);
    assert!(fc.sink_span.lo < fc.sink_span.hi);
    assert_eq!(d.contracts[0].text, "secret : Secret ⇒ result.1 : Public");
    assert_eq!(
        d.contracts[0].values,
        vec!["secret", "Secret", "result.1", "Public"]
    );

    let sf = decl_named(&f, "short_flow");
    let sf_fc = sf.contracts[0].flow.as_ref().expect("short flow clause");
    assert_eq!(sf_fc.source, "secret");
    assert_eq!(sf_fc.source_label, "");
    assert_eq!(sf_fc.arrow, "->");
    assert_eq!(sf_fc.sink, "public");
    assert_eq!(sf_fc.sink_label, "");
    assert_eq!(sf.contracts[0].text, "secret -> public");

    // Formatting round-trip must be lossless and idempotent.
    let formatted = format(&f);
    let reparsed = must_parse(&formatted);
    assert_eq!(tree_diff(&f, &reparsed), None);
    assert_eq!(format(&reparsed), formatted);

    // Malformed flow clauses must be rejected structurally.
    let bad = "module t where\n  fn bad : Int\n    flow { secret }\n    = 0\n";
    assert!(parse(bad.as_bytes(), Hash::bytes(bad.as_bytes())).is_err());
}

#[test]
fn helper_formatters_smoke() {
    let f = must_parse("module t where\n  fn f (x : Int) {y : Nat} [Eq a] : Int = x + 1\n");
    let d = decl_named(&f, "f");
    assert_eq!(format_binders(&d.binders), " (x : Int) {y : Nat} [Eq a]");
    assert_eq!(format_type(d.result.as_ref().unwrap()), "Int");
    assert_eq!(format_inline(d.body.as_ref().unwrap()), "x + 1");
}

proptest! {
    #[test]
    fn nfc_is_idempotent_for_arbitrary_unicode(s in ".*") {
        let first = normalize(s.as_bytes()).expect("valid utf8 normalizes");
        let second = normalize(&first).expect("already nfc");
        prop_assert_eq!(first, second);
    }

    #[test]
    fn line_column_is_monotonic(s in "[a-z \t\n\r]{0,128}") {
        let bytes = s.as_bytes();
        let mut prev = (1usize, 1usize);
        for off in 0..=bytes.len() {
            let cur = line_column(bytes, off);
            prop_assert!(cur >= prev);
            prev = cur;
        }
    }
}
