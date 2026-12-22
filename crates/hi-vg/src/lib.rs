//! State-of-the-art Value-Graph Translation Validator (`hi-vg`) for HILANG.
//!
//! Encodes two programs into one shared gated-SSA value graph (Tristan,
//! Govereau, and Morrisett, PLDI 2011), normalizes it via sound e-graph
//! rewrites, and decides equivalence (including cyclic loops) by the coarsest
//! bisimulation with lexicographic loop-descent soundness.

mod address;
mod bisim;
mod calls;
mod choice;
mod erase;
mod fingerprint;
mod gamma;
mod graph;
mod induction;
mod knownbits;
mod loops;
mod prop;
mod prover;
mod ranges;
mod table;

#[cfg(test)]
mod tests;

pub use graph::{
    DecodeError, Graph, KidList, MAGIC, Node, SYM_COPY, SYM_FILL, SYM_GET, SYM_W, VerifyError,
    VgOp, append_uvarint, commuted_pair, decode, encode_proof, intern_sym, intern_text,
    is_world_text, memory_neutral, read_uvarint, resolve_sym, resolve_text, verify_proof,
    world_text,
};
pub use hi_base::{Sym, VgNodeId};
pub use prover::{Prover, Stats, prove, prove_with_stats};
