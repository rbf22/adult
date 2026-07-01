//! Parameter types for the search space.

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ParamKind {
    NumericalContinuous,
    NumericalDiscrete,
    Categorical,
    Encoded,
    Custom,
    Task,
}

impl std::fmt::Display for ParamKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParamKind::NumericalContinuous => write!(f, "numerical_continuous"),
            ParamKind::NumericalDiscrete => write!(f, "numerical_discrete"),
            ParamKind::Categorical => write!(f, "categorical"),
            ParamKind::Encoded => write!(f, "encoded"),
            ParamKind::Custom => write!(f, "custom"),
            ParamKind::Task => write!(f, "task"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ParamValue {
    Float(f64),
    Int(i64),
    Str(String),
}

impl ParamValue {
    pub fn as_f64(&self) -> f64 {
        match self {
            ParamValue::Float(v) => *v,
            ParamValue::Int(v) => *v as f64,
            ParamValue::Str(_) => f64::NAN,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            ParamValue::Str(s) => Some(s),
            _ => None,
        }
    }
}

impl std::fmt::Display for ParamValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParamValue::Float(v) => write!(f, "{v}"),
            ParamValue::Int(v) => write!(f, "{v}"),
            ParamValue::Str(v) => write!(f, "{v}"),
        }
    }
}

#[derive(Debug, Error)]
pub enum ParameterError {
    #[error("parameter '{0}' requires values for kind '{1}'")]
    MissingValues(String, String),
    #[error("parameter '{0}' requires bounds for continuous kind")]
    MissingBounds(String),
    #[error("parameter '{0}': lower bound must be < upper bound")]
    InvalidBounds(String),
    #[error("parameter '{0}' requires an encoder for encoded kind")]
    MissingEncoder(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Parameter {
    pub name: String,
    pub kind: ParamKind,
    pub values: Option<Vec<ParamValue>>,
    pub bounds: Option<(f64, f64)>,
    pub tolerance: f64,
    pub encoder: Option<String>,
    pub encoder_config: Option<serde_json::Value>,
    pub data: Option<std::collections::HashMap<String, String>>,
}

impl Parameter {
    pub fn new(name: impl Into<String>, kind: ParamKind) -> Self {
        Self {
            name: name.into(),
            kind,
            values: None,
            bounds: None,
            tolerance: 0.0,
            encoder: None,
            encoder_config: None,
            data: None,
        }
    }

    pub fn with_values(mut self, values: Vec<ParamValue>) -> Self {
        self.values = Some(values);
        self
    }

    pub fn with_bounds(mut self, lower: f64, upper: f64) -> Self {
        self.bounds = Some((lower, upper));
        self
    }

    pub fn validate(&self) -> Result<(), ParameterError> {
        match self.kind {
            ParamKind::NumericalDiscrete | ParamKind::Categorical => {
                if self.values.is_none() {
                    return Err(ParameterError::MissingValues(
                        self.name.clone(),
                        self.kind.to_string(),
                    ));
                }
            }
            ParamKind::NumericalContinuous => {
                if let Some((lo, hi)) = self.bounds {
                    if lo >= hi {
                        return Err(ParameterError::InvalidBounds(self.name.clone()));
                    }
                } else {
                    return Err(ParameterError::MissingBounds(self.name.clone()));
                }
            }
            ParamKind::Encoded => {
                if self.encoder.is_none() {
                    return Err(ParameterError::MissingEncoder(self.name.clone()));
                }
            }
            ParamKind::Custom => {}
            ParamKind::Task => {
                if self.values.is_none() {
                    return Err(ParameterError::MissingValues(
                        self.name.clone(),
                        self.kind.to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn n_categories(&self) -> Option<usize> {
        self.values.as_ref().map(|v| v.len())
    }

    pub fn is_continuous(&self) -> bool {
        self.kind == ParamKind::NumericalContinuous
    }

    pub fn is_discrete(&self) -> bool {
        matches!(
            self.kind,
            ParamKind::NumericalDiscrete | ParamKind::Categorical
        )
    }

    pub fn is_encoded(&self) -> bool {
        self.kind == ParamKind::Encoded
    }

    pub fn is_task(&self) -> bool {
        self.kind == ParamKind::Task
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_continuous_validation() {
        let p = Parameter::new("temp", ParamKind::NumericalContinuous).with_bounds(0.0, 100.0);
        assert!(p.validate().is_ok());
    }

    #[test]
    fn test_continuous_invalid_bounds() {
        let p = Parameter::new("temp", ParamKind::NumericalContinuous).with_bounds(100.0, 0.0);
        assert!(p.validate().is_err());
    }

    #[test]
    fn test_discrete_requires_values() {
        let p = Parameter::new("cat", ParamKind::Categorical);
        assert!(p.validate().is_err());
    }

    #[test]
    fn test_encoded_requires_encoder() {
        let p = Parameter::new("mol", ParamKind::Encoded);
        assert!(p.validate().is_err());
    }
}
