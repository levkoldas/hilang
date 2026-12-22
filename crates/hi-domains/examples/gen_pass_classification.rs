//! Generates `docs/reference/pass-classification.md` from the 529-pass registry.

fn main() {
    print!("{}", hi_domains::classification_md(hi_domains::pass_specs()));
}
