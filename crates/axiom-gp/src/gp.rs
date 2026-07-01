//! Gaussian Process fitting and posterior prediction.

use crate::kernel::{create_kernel, Kernel};
use nalgebra::{DMatrix, DVector};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GPError {
    #[error("no training data provided")]
    NoData,
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("Cholesky decomposition failed (matrix not positive definite)")]
    CholeskyFailed,
    #[error("optimization failed: {0}")]
    OptimizationFailed(String),
}

/// GP posterior prediction result.
#[derive(Debug, Clone)]
pub struct GPPrediction {
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
}

/// Gaussian Process regressor with Cholesky-based fitting.
pub struct GPRegressor {
    kernel: Box<dyn Kernel>,
    noise: f64,
    normalize: bool,
    x_mean: Option<DVector<f64>>,
    x_std: Option<DVector<f64>>,
    y_mean: Option<f64>,
    y_std: Option<f64>,
    x_train: Option<DMatrix<f64>>,
    y_train: Option<DVector<f64>>,
    l_chol: Option<DMatrix<f64>>,
    alpha: Option<DVector<f64>>,
}

impl GPRegressor {
    /// Create a new GP regressor.
    pub fn new(kernel_name: &str, length_scale: f64, variance: f64, noise: f64, normalize: bool) -> Self {
        Self {
            kernel: create_kernel(kernel_name, length_scale, variance),
            noise: noise.max(1e-12),
            normalize,
            x_mean: None,
            x_std: None,
            y_mean: None,
            y_std: None,
            x_train: None,
            y_train: None,
            l_chol: None,
            alpha: None,
        }
    }

    /// Fit the GP to training data.
    /// X: (n_samples, n_features), y: (n_samples,)
    pub fn fit(&mut self, x: &DMatrix<f64>, y: &DVector<f64>) -> Result<(), GPError> {
        if x.nrows() == 0 {
            return Err(GPError::NoData);
        }
        if y.len() != x.nrows() {
            return Err(GPError::DimensionMismatch {
                expected: x.nrows(),
                actual: y.len(),
            });
        }

        // Normalize
        let (x_norm, y_norm) = if self.normalize {
            let x_mean = x.column_mean();
            let x_std = (0..x.ncols())
                .map(|j| {
                    let col = x.column(j);
                    let s = col.iter().map(|v| (v - x_mean[j]).powi(2)).sum::<f64>().sqrt()
                        / (x.nrows() as f64).sqrt();
                    if s < 1e-10 { 1.0 } else { s }
                })
                .collect::<Vec<_>>();

            let y_mean = y.mean();
            let y_std = {
                let s = y.iter().map(|v| (v - y_mean).powi(2)).sum::<f64>().sqrt()
                    / (y.len() as f64).sqrt();
                if s < 1e-10 { 1.0 } else { s }
            };

            let x_mean_vec: Vec<f64> = x_mean.iter().copied().collect();
            let x_std_vec: Vec<f64> = x_std.clone();

            self.x_mean = Some(DVector::from_iterator(x_mean_vec.len(), x_mean_vec.iter().copied()));
            self.x_std = Some(DVector::from_iterator(x_std_vec.len(), x_std_vec.iter().copied()));
            self.y_mean = Some(y_mean);
            self.y_std = Some(y_std);

            let x_n = normalize_matrix(x, &x_mean_vec, &x_std_vec);
            let y_n = (y - DVector::from_element(y.len(), y_mean)) / y_std;
            (x_n, y_n)
        } else {
            (x.clone(), y.clone())
        };

        // Compute kernel matrix K + noise*I
        let k = self.kernel.compute(&x_norm, &x_norm);
        let n = x_norm.nrows();
        let k_noisy = k + DMatrix::identity(n, n) * self.noise;

        // Cholesky decomposition
        let l = k_noisy.cholesky().ok_or(GPError::CholeskyFailed)?.l();

        // Solve L * z = y → z = L^{-1} * y
        let z = l.solve_lower_triangular(&y_norm).ok_or(GPError::CholeskyFailed)?;

        // Solve L^T * alpha = z → alpha = L^{-T} * z
        let alpha = l.transpose().solve_upper_triangular(&z).ok_or(GPError::CholeskyFailed)?;

        self.x_train = Some(x_norm);
        self.y_train = Some(y_norm);
        self.l_chol = Some(l);
        self.alpha = Some(alpha);

        Ok(())
    }

    /// Predict at new points.
    /// X: (n_points, n_features)
    pub fn predict(&self, x: &DMatrix<f64>) -> Result<GPPrediction, GPError> {
        let x_train = self.x_train.as_ref().ok_or(GPError::NoData)?;
        let l = self.l_chol.as_ref().ok_or(GPError::NoData)?;
        let alpha = self.alpha.as_ref().ok_or(GPError::NoData)?;

        // Normalize test points
        let x_test = if self.normalize {
            let x_mean = self.x_mean.as_ref().unwrap();
            let x_std = self.x_std.as_ref().unwrap();
            normalize_matrix(x, &x_mean.as_slice(), &x_std.as_slice())
        } else {
            x.clone()
        };

        // Compute K* (train × test)
        let k_star = self.kernel.compute(x_train, &x_test);

        // Mean: K*^T * alpha
        let mean_norm = k_star.transpose() * alpha;

        // Variance: k(x,x) - K*^T * (K + sigma^2 I)^{-1} * K*
        // = k(x,x) - ||L^{-1} K*||^2
        let v = l.solve_lower_triangular(&k_star).ok_or(GPError::CholeskyFailed)?;
        let k_star_star = self.kernel.compute(&x_test, &x_test);

        let mut var = Vec::with_capacity(x_test.nrows());
        for i in 0..x_test.nrows() {
            let v_col_norm = v.column(i).norm_squared();
            let kss = k_star_star[(i, i)];
            let var_i = (kss - v_col_norm).max(0.0);
            var.push(var_i);
        }

        // Denormalize
        let (mean, std) = if self.normalize {
            let y_std = self.y_std.unwrap();
            let mean = mean_norm.iter().map(|v| v * y_std + self.y_mean.unwrap()).collect();
            let std = var.iter().map(|v| v.sqrt() * y_std).collect();
            (mean, std)
        } else {
            (mean_norm.iter().copied().collect(), var.iter().map(|v| v.sqrt()).collect())
        };

        Ok(GPPrediction { mean, std })
    }

    /// Log marginal likelihood.
    pub fn log_marginal_likelihood(&self) -> Option<f64> {
        let y = self.y_train.as_ref()?;
        let l = self.l_chol.as_ref()?;
        let alpha = self.alpha.as_ref()?;

        let n = y.len() as f64;
        let log_det: f64 = (0..l.nrows()).map(|i| 2.0 * l[(i, i)].ln()).sum();
        let quad: f64 = y.dot(alpha);

        Some(-0.5 * (quad + log_det + n * (2.0 * std::f64::consts::PI).ln()))
    }

    /// Get the kernel.
    pub fn kernel(&self) -> &dyn Kernel {
        self.kernel.as_ref()
    }

    /// Get a mutable reference to the kernel.
    pub fn kernel_mut(&mut self) -> &mut Box<dyn Kernel> {
        &mut self.kernel
    }
}

fn normalize_matrix(x: &DMatrix<f64>, mean: &[f64], std: &[f64]) -> DMatrix<f64> {
    let mut result = x.clone();
    for j in 0..result.ncols() {
        for i in 0..result.nrows() {
            result[(i, j)] = (result[(i, j)] - mean[j]) / std[j];
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gp_fit_predict() {
        let mut gp = GPRegressor::new("rbf", 1.0, 1.0, 1e-6, true);

        // Simple 1D function: y = x^2
        let x = DMatrix::from_rows(&[
            DVector::from_vec(vec![-1.0]).transpose(),
            DVector::from_vec(vec![-0.5]).transpose(),
            DVector::from_vec(vec![0.0]).transpose(),
            DVector::from_vec(vec![0.5]).transpose(),
            DVector::from_vec(vec![1.0]).transpose(),
        ]);
        let y = DVector::from_vec(vec![1.0, 0.25, 0.0, 0.25, 1.0]);

        gp.fit(&x, &y).expect("fit should succeed");

        // Predict at training points — should be close to actual values
        let pred = gp.predict(&x).expect("predict should succeed");
        for i in 0..y.len() {
            assert!((pred.mean[i] - y[i]).abs() < 0.5, "prediction at training point {i} should be close");
        }
    }

    #[test]
    fn test_gp_no_data_error() {
        let mut gp = GPRegressor::new("rbf", 1.0, 1.0, 1e-6, true);
        let x = DMatrix::zeros(0, 1);
        let y = DVector::zeros(0);
        assert!(gp.fit(&x, &y).is_err());
    }

    #[test]
    fn test_gp_dimension_mismatch() {
        let mut gp = GPRegressor::new("rbf", 1.0, 1.0, 1e-6, true);
        let x = DMatrix::zeros(3, 1);
        let y = DVector::zeros(2);
        assert!(gp.fit(&x, &y).is_err());
    }
}
