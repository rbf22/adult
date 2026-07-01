//! Search space enumeration: Cartesian product generation for discrete parameters,
//! sampling for continuous parameters.

use crate::constraints::Constraint;
use crate::parameters::{ParamValue, Parameter};
use rayon::prelude::*;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SearchSpaceError {
    #[error("no parameters defined")]
    Empty,
    #[error("parameter validation failed: {0}")]
    ValidationFailed(String),
    #[error("discrete candidate count overflow: {0}")]
    Overflow(u128),
}

/// A search space defined by parameters and optional constraints.
#[derive(Debug, Clone)]
pub struct SearchSpace {
    pub parameters: Vec<Parameter>,
    pub constraints: Vec<Constraint>,
}

impl SearchSpace {
    pub fn new(parameters: Vec<Parameter>) -> Result<Self, SearchSpaceError> {
        Self::with_constraints(parameters, vec![])
    }

    pub fn with_constraints(
        parameters: Vec<Parameter>,
        constraints: Vec<Constraint>,
    ) -> Result<Self, SearchSpaceError> {
        if parameters.is_empty() {
            return Err(SearchSpaceError::Empty);
        }
        for p in &parameters {
            p.validate()
                .map_err(|e| SearchSpaceError::ValidationFailed(e.to_string()))?;
        }
        // Check unique names
        let names: Vec<&str> = parameters.iter().map(|p| p.name.as_str()).collect();
        let unique: std::collections::HashSet<&str> = names.iter().copied().collect();
        if names.len() != unique.len() {
            return Err(SearchSpaceError::ValidationFailed(
                "duplicate parameter names".into(),
            ));
        }
        Ok(Self {
            parameters,
            constraints,
        })
    }

    /// Number of discrete candidates (Cartesian product of discrete/encoded parameters).
    pub fn n_discrete_candidates(&self) -> usize {
        let disc: Vec<&Parameter> = self
            .parameters
            .iter()
            .filter(|p| p.is_discrete() || p.is_encoded() || p.is_task())
            .collect();
        if disc.is_empty() {
            return 1;
        }
        let mut total: usize = 1;
        for p in disc {
            if let Some(n) = p.n_categories() {
                total = total.saturating_mul(n);
            }
        }
        total
    }

    pub fn parameter_names(&self) -> Vec<&str> {
        self.parameters.iter().map(|p| p.name.as_str()).collect()
    }

    pub fn discrete_parameters(&self) -> Vec<&Parameter> {
        self.parameters.iter().filter(|p| p.is_discrete()).collect()
    }

    pub fn continuous_parameters(&self) -> Vec<&Parameter> {
        self.parameters
            .iter()
            .filter(|p| p.is_continuous())
            .collect()
    }

    pub fn encoded_parameters(&self) -> Vec<&Parameter> {
        self.parameters.iter().filter(|p| p.is_encoded()).collect()
    }

    /// Enumerate all discrete candidate combinations (Cartesian product).
    /// Returns a list of (param_name, param_value) tuples for each candidate.
    pub fn enumerate_discrete(&self) -> Vec<Vec<(String, ParamValue)>> {
        let disc: Vec<&Parameter> = self
            .parameters
            .iter()
            .filter(|p| p.is_discrete() || p.is_encoded() || p.is_task())
            .collect();

        if disc.is_empty() {
            return vec![vec![]];
        }

        // Build Cartesian product iteratively
        let mut result: Vec<Vec<(String, ParamValue)>> = vec![vec![]];

        for param in &disc {
            let values = param.values.as_ref().expect("discrete param has values");
            let mut new_result = Vec::with_capacity(result.len() * values.len());
            for existing in &result {
                for val in values {
                    let mut candidate = existing.clone();
                    candidate.push((param.name.clone(), val.clone()));
                    new_result.push(candidate);
                }
            }
            result = new_result;
        }

        // Filter by constraints
        if self.constraints.is_empty() {
            return result;
        }

        result
            .into_par_iter()
            .filter(|candidate| {
                let candidate_map: std::collections::HashMap<&str, &ParamValue> = candidate
                    .iter()
                    .map(|(name, val)| (name.as_str(), val))
                    .collect();
                self.constraints
                    .iter()
                    .all(|c| c.evaluate(&candidate_map))
            })
            .collect()
    }

    /// Enumerate discrete candidates as a flat f64 matrix (rows = candidates, cols = params).
    /// String values are mapped to their index in the values list.
    pub fn enumerate_discrete_matrix(&self) -> Vec<Vec<f64>> {
        let candidates = self.enumerate_discrete();
        let disc: Vec<&Parameter> = self
            .parameters
            .iter()
            .filter(|p| p.is_discrete() || p.is_encoded() || p.is_task())
            .collect();

        candidates
            .iter()
            .map(|candidate| {
                let mut row = Vec::with_capacity(disc.len());
                for param in &disc {
                    let val = candidate
                        .iter()
                        .find(|(name, _)| name == &param.name)
                        .map(|(_, v)| v.clone())
                        .unwrap_or(ParamValue::Float(f64::NAN));
                    // Map to index for categorical, or as_f64 for numerical
                    if let Some(values) = &param.values {
                        let idx = values.iter().position(|v| v == &val).unwrap_or(0);
                        row.push(idx as f64);
                    } else {
                        row.push(val.as_f64());
                    }
                }
                row
            })
            .collect()
    }

    /// Sample continuous parameter values uniformly within bounds.
    pub fn sample_continuous(
        &self,
        n_samples: usize,
        rng: &mut rand_chacha::ChaCha8Rng,
    ) -> Vec<Vec<f64>> {
        use rand::Rng;

        let cont = self.continuous_parameters();
        if cont.is_empty() {
            return vec![vec![]; n_samples];
        }

        (0..n_samples)
            .map(|_| {
                cont.iter()
                    .map(|p| {
                        let (lo, hi) = p.bounds.unwrap();
                        rng.gen_range(lo..=hi)
                    })
                    .collect()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parameters::ParamKind;

    fn make_simple_space() -> SearchSpace {
        SearchSpace::new(vec![
            Parameter::new("a", ParamKind::Categorical)
                .with_values(vec![
                    ParamValue::Str("x".into()),
                    ParamValue::Str("y".into()),
                ]),
            Parameter::new("b", ParamKind::NumericalDiscrete)
                .with_values(vec![ParamValue::Int(1), ParamValue::Int(2), ParamValue::Int(3)]),
        ])
        .unwrap()
    }

    #[test]
    fn test_enumerate_discrete() {
        let ss = make_simple_space();
        let candidates = ss.enumerate_discrete();
        assert_eq!(candidates.len(), 6); // 2 * 3
    }

    #[test]
    fn test_n_discrete_candidates() {
        let ss = make_simple_space();
        assert_eq!(ss.n_discrete_candidates(), 6);
    }

    #[test]
    fn test_continuous_only() {
        let ss = SearchSpace::new(vec![
            Parameter::new("x", ParamKind::NumericalContinuous).with_bounds(0.0, 1.0),
        ])
        .unwrap();
        assert_eq!(ss.n_discrete_candidates(), 1);
    }

    #[test]
    fn test_empty_space_errors() {
        let result = SearchSpace::new(vec![]);
        assert!(result.is_err());
    }

    #[test]
    fn test_duplicate_names_error() {
        let result = SearchSpace::new(vec![
            Parameter::new("x", ParamKind::NumericalContinuous).with_bounds(0.0, 1.0),
            Parameter::new("x", ParamKind::NumericalContinuous).with_bounds(0.0, 1.0),
        ]);
        assert!(result.is_err());
    }
}
