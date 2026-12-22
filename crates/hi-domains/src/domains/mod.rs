//! Complete registry of all 40 domain families (53 domain tables, 452 domain
//! passes, 44 `--emit` domain artifacts) grouped into 8 cohesive categories.

pub mod concurrency;
pub mod crypto_quantum;
pub mod data_algo;
pub mod hardware;
pub mod language_core;
pub mod ml_agents;
pub mod systems;
pub mod verification;

use crate::domain::DomainTable;

/// Returns every domain table across all 8 category modules.
pub fn all_domain_tables() -> Vec<&'static DomainTable> {
    let mut tables = Vec::with_capacity(53);
    tables.extend_from_slice(systems::tables());
    tables.extend_from_slice(concurrency::tables());
    tables.extend_from_slice(verification::tables());
    tables.extend_from_slice(crypto_quantum::tables());
    tables.extend_from_slice(ml_agents::tables());
    tables.extend_from_slice(data_algo::tables());
    tables.extend_from_slice(hardware::tables());
    tables.extend_from_slice(language_core::tables());
    tables
}
