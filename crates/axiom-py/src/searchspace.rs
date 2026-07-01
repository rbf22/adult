//! PyO3 wrappers for SearchSpace.

use axiom_core::{ParamKind, ParamValue, Parameter, SearchSpace};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods, PyList};
use pyo3::Bound;

fn get_str(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<String> {
    dict.get_item(key)?
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("missing '{key}'")))?
        .extract()
}

fn get_optional<'py>(
    dict: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<Bound<'py, pyo3::PyAny>>> {
    let item = dict.get_item(key)?;
    Ok(item.filter(|i| !i.is_none()))
}

#[pyclass(name = "SearchSpace")]
pub struct PySearchSpace {
    inner: SearchSpace,
}

#[pymethods]
impl PySearchSpace {
    /// Create a new SearchSpace from a list of parameter specs.
    /// Each spec is a dict with keys: name, kind, values (optional), bounds (optional), encoder (optional)
    #[new]
    #[pyo3(signature = (parameters, constraints=None))]
    fn new(
        parameters: &Bound<'_, PyList>,
        constraints: Option<&Bound<'_, PyList>>,
    ) -> PyResult<Self> {
        let mut params = Vec::new();
        for item in parameters.iter() {
            let dict = item.cast::<PyDict>().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err("each parameter must be a dict")
            })?;
            let name = get_str(dict, "name")?;
            let kind_str = get_str(dict, "kind")?;
            let kind = match kind_str.as_str() {
                "numerical_continuous" => ParamKind::NumericalContinuous,
                "numerical_discrete" => ParamKind::NumericalDiscrete,
                "categorical" => ParamKind::Categorical,
                "encoded" => ParamKind::Encoded,
                "custom" => ParamKind::Custom,
                "task" => ParamKind::Task,
                _ => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "unknown kind: {kind_str}"
                    )))
                }
            };

            let mut param = Parameter::new(name, kind);

            if let Some(values_item) = get_optional(dict, "values")? {
                let values: Vec<Bound<'_, pyo3::PyAny>> = values_item.extract()?;
                let param_values: Vec<ParamValue> = values
                    .iter()
                    .map(|v| {
                        if let Ok(f) = v.extract::<f64>() {
                            ParamValue::Float(f)
                        } else if let Ok(i) = v.extract::<i64>() {
                            ParamValue::Int(i)
                        } else if let Ok(s) = v.extract::<String>() {
                            ParamValue::Str(s)
                        } else {
                            ParamValue::Str(v.to_string())
                        }
                    })
                    .collect();
                param = param.with_values(param_values);
            }

            if let Some(bounds_item) = get_optional(dict, "bounds")? {
                let bounds: (f64, f64) = bounds_item.extract()?;
                param = param.with_bounds(bounds.0, bounds.1);
            }

            if let Some(encoder_item) = get_optional(dict, "encoder")? {
                let encoder: String = encoder_item.extract()?;
                param.encoder = Some(encoder);
            }

            params.push(param);
        }

        let constraints_vec = Vec::new();
        let _ = constraints; // TODO: parse constraints

        let ss = SearchSpace::with_constraints(params, constraints_vec)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

        Ok(Self { inner: ss })
    }

    /// Number of discrete candidates.
    #[getter]
    fn n_discrete_candidates(&self) -> usize {
        self.inner.n_discrete_candidates()
    }

    /// Parameter names.
    #[getter]
    fn parameter_names(&self) -> Vec<String> {
        self.inner
            .parameter_names()
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    /// Enumerate discrete candidates as a list of dicts.
    fn enumerate(&self) -> Vec<std::collections::HashMap<String, String>> {
        let candidates = self.inner.enumerate_discrete();
        candidates
            .into_iter()
            .map(|cand| {
                cand.into_iter()
                    .map(|(name, val)| (name, val.to_string()))
                    .collect()
            })
            .collect()
    }

    /// Enumerate discrete candidates as a flat f64 matrix (list of lists).
    fn enumerate_matrix(&self) -> Vec<Vec<f64>> {
        self.inner.enumerate_discrete_matrix()
    }
}
