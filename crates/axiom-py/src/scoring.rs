//! PyO3 wrappers for candidate scoring.

use axiom_core::scoring::score_candidates;
use pyo3::prelude::*;

/// Score candidates by acquisition function.
/// Returns (indices, scores) as two lists.
#[pyfunction]
#[pyo3(signature = (predictions, uncertainties, acquisition, best_so_far, exploration_weight=0.1))]
pub fn py_score_candidates(
    predictions: Vec<f64>,
    uncertainties: Vec<f64>,
    acquisition: &str,
    best_so_far: f64,
    exploration_weight: f64,
) -> (Vec<i64>, Vec<f64>) {
    let scores = score_candidates(
        &predictions,
        &uncertainties,
        acquisition,
        best_so_far,
        exploration_weight,
    );

    let indices: Vec<i64> = scores.iter().map(|s| s.index as i64).collect();
    let values: Vec<f64> = scores.iter().map(|s| s.score).collect();

    (indices, values)
}
