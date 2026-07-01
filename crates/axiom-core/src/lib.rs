//! axiom-core: Core types, search space enumeration, constraint evaluation, and candidate scoring.

pub mod parameters;
pub mod searchspace;
pub mod constraints;
pub mod scoring;

pub use parameters::{ParamKind, ParamValue, Parameter};
pub use searchspace::SearchSpace;
pub use constraints::{Constraint, ConstraintKind, ConstraintOperator};
pub use scoring::{score_candidates, CandidateScore};
