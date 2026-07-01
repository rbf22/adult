//! Constraint evaluation: filter candidates by boolean expressions.

use crate::parameters::ParamValue;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintKind {
    Exclude,
    Include,
    Sum,
    Product,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintOperator {
    #[serde(rename = "==")]
    Eq,
    #[serde(rename = "!=")]
    Ne,
    #[serde(rename = "<")]
    Lt,
    #[serde(rename = "<=")]
    Le,
    #[serde(rename = ">")]
    Gt,
    #[serde(rename = ">=")]
    Ge,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Constraint {
    pub kind: ConstraintKind,
    pub parameters: Vec<String>,
    pub operator: Option<ConstraintOperator>,
    pub threshold: Option<f64>,
    /// For exclude/include: parameter name → list of values (as strings for comparison)
    pub values: Option<HashMap<String, Vec<String>>>,
}

impl Constraint {
    /// Evaluate whether a candidate satisfies this constraint.
    /// Returns true if the candidate is valid.
    pub fn evaluate(&self, candidate: &HashMap<&str, &ParamValue>) -> bool {
        match self.kind {
            ConstraintKind::Exclude => {
                if let Some(ref values) = self.values {
                    for (param, excluded) in values {
                        if let Some(val) = candidate.get(param.as_str()) {
                            let val_str = val.to_string();
                            if excluded.iter().any(|ex| ex == &val_str) {
                                return false;
                            }
                        }
                    }
                }
                true
            }
            ConstraintKind::Include => {
                if let Some(ref values) = self.values {
                    for (param, included) in values {
                        if let Some(val) = candidate.get(param.as_str()) {
                            let val_str = val.to_string();
                            if !included.iter().any(|inc| inc == &val_str) {
                                return false;
                            }
                        }
                    }
                }
                true
            }
            ConstraintKind::Sum => {
                if let (Some(op), Some(threshold)) = (self.operator, self.threshold) {
                    let total: f64 = self
                        .parameters
                        .iter()
                        .filter_map(|p| candidate.get(p.as_str()))
                        .map(|v| v.as_f64())
                        .sum();
                    Self::compare(total, op, threshold)
                } else {
                    true
                }
            }
            ConstraintKind::Product => {
                if let (Some(op), Some(threshold)) = (self.operator, self.threshold) {
                    let product: f64 = self
                        .parameters
                        .iter()
                        .filter_map(|p| candidate.get(p.as_str()))
                        .map(|v| v.as_f64())
                        .product();
                    Self::compare(product, op, threshold)
                } else {
                    true
                }
            }
        }
    }

    fn compare(value: f64, op: ConstraintOperator, threshold: f64) -> bool {
        match op {
            ConstraintOperator::Eq => value == threshold,
            ConstraintOperator::Ne => value != threshold,
            ConstraintOperator::Lt => value < threshold,
            ConstraintOperator::Le => value <= threshold,
            ConstraintOperator::Gt => value > threshold,
            ConstraintOperator::Ge => value >= threshold,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_candidate() -> HashMap<&'static str, ParamValue> {
        let mut m = HashMap::new();
        m.insert("a", ParamValue::Str("x".into()));
        m.insert("b", ParamValue::Int(5));
        m.insert("c", ParamValue::Float(2.0));
        m
    }

    #[test]
    fn test_exclude() {
        let candidate = make_candidate();
        let ref_map: HashMap<&str, &ParamValue> =
            candidate.iter().map(|(k, v)| (*k, v)).collect();

        let constraint = Constraint {
            kind: ConstraintKind::Exclude,
            parameters: vec!["a".into()],
            operator: None,
            threshold: None,
            values: Some(HashMap::from([(
                "a".to_string(),
                vec!["x".to_string()],
            )])),
        };

        assert!(!constraint.evaluate(&ref_map));

        let constraint2 = Constraint {
            kind: ConstraintKind::Exclude,
            parameters: vec!["a".into()],
            operator: None,
            threshold: None,
            values: Some(HashMap::from([(
                "a".to_string(),
                vec!["z".to_string()],
            )])),
        };

        assert!(constraint2.evaluate(&ref_map));
    }

    #[test]
    fn test_sum_constraint() {
        let candidate = make_candidate();
        let ref_map: HashMap<&str, &ParamValue> =
            candidate.iter().map(|(k, v)| (*k, v)).collect();

        let constraint = Constraint {
            kind: ConstraintKind::Sum,
            parameters: vec!["b".into(), "c".into()],
            operator: Some(ConstraintOperator::Le),
            threshold: Some(10.0),
            values: None,
        };

        // b=5, c=2.0 → sum=7.0 ≤ 10 → true
        assert!(constraint.evaluate(&ref_map));

        let constraint2 = Constraint {
            kind: ConstraintKind::Sum,
            parameters: vec!["b".into(), "c".into()],
            operator: Some(ConstraintOperator::Gt),
            threshold: Some(10.0),
            values: None,
        };

        // 7.0 > 10 → false
        assert!(!constraint2.evaluate(&ref_map));
    }
}
