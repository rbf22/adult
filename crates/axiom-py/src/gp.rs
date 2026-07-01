//! PyO3 wrappers for GPRegressor.

use axiom_gp::GPRegressor;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

#[pyclass(name = "GPRegressor")]
pub struct PyGPRegressor {
    inner: Option<GPRegressor>,
    kernel_name: String,
    length_scale: f64,
    variance: f64,
    noise: f64,
    normalize: bool,
}

#[pymethods]
impl PyGPRegressor {
    /// Create a new GPRegressor.
    #[new]
    #[pyo3(signature = (kernel="matern_5_2", length_scale=1.0, variance=1.0, noise=1e-6, normalize=true))]
    fn new(
        kernel: &str,
        length_scale: f64,
        variance: f64,
        noise: f64,
        normalize: bool,
    ) -> Self {
        Self {
            inner: None,
            kernel_name: kernel.to_string(),
            length_scale,
            variance,
            noise,
            normalize,
        }
    }

    /// Fit the GP to training data.
    /// X: (n_samples, n_features), y: (n_samples,)
    fn fit(
        &mut self,
        x: PyReadonlyArray2<'_, f64>,
        y: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<()> {
        let x_array = x.as_array();
        let y_array = y.as_array();

        let n = x_array.shape()[0];
        let d = x_array.shape()[1];

        if y_array.shape() != [n, 1] && y_array.shape() != [n] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "y shape mismatch: expected ({n}, 1) or ({n},), got {:?}",
                y_array.shape()
            )));
        }

        let x_matrix = nalgebra::DMatrix::from_iterator(n, d, x_array.iter().copied());
        let y_vec = nalgebra::DVector::from_iterator(n, y_array.iter().copied());

        let mut gp = GPRegressor::new(
            &self.kernel_name,
            self.length_scale,
            self.variance,
            self.noise,
            self.normalize,
        );

        gp.fit(&x_matrix, &y_vec)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        self.inner = Some(gp);
        Ok(())
    }

    /// Predict at new points.
    /// Returns (mean, std) as two 1D arrays.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let gp = self
            .inner
            .as_ref()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("GP not fitted"))?;

        let x_array = x.as_array();
        let n = x_array.shape()[0];
        let d = x_array.shape()[1];

        let x_matrix = nalgebra::DMatrix::from_iterator(n, d, x_array.iter().copied());

        let pred = gp
            .predict(&x_matrix)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        let mean = pred.mean.into_pyarray(py);
        let std = pred.std.into_pyarray(py);

        Ok((mean, std))
    }

    /// Log marginal likelihood.
    #[getter]
    fn log_marginal_likelihood(&self) -> Option<f64> {
        self.inner.as_ref().and_then(|gp| gp.log_marginal_likelihood())
    }
}
