//! PyO3 bindings for axiom-core and axiom-gp.
//!
//! This module exposes Rust-accelerated functions to Python via PyO3.
//! The Python package `axiom._rust` imports from this crate.

use pyo3::prelude::*;

mod searchspace;
mod gp;
mod scoring;

/// Python module initialization.
#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<searchspace::PySearchSpace>()?;
    m.add_class::<gp::PyGPRegressor>()?;
    m.add_function(wrap_pyfunction!(scoring::py_score_candidates, m)?)?;
    m.add("__rust_available__", true)?;
    Ok(())
}
