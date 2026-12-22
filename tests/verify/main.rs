//! Independent-verifier integration tests (AGENTS.md Phase 4.4 / Phase 7.1).
//!
//! Each submodule drives the public producer → verifier boundary the way the
//! artifact pipeline will: a pass proposes rewrites/decisions, the
//! independent checker disposes, and adversarial (tampered) inputs must be
//! rejected rather than trusted.

mod dps;
mod dps_facts;
mod spp;
mod doradd0;
mod doradd1;
mod t1_numeric;
mod t1_mem;
mod t3_calls;
mod tripcount;
mod bytecode_to_pcssa;
mod facts;
mod facts2;
mod facts3;
mod memssa;
mod t2;
mod t5;
mod summary;
mod t4;
mod bounds_strict;
mod pipeline;
mod relational;
