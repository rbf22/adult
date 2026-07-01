//! Kernel functions for Gaussian Processes.

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// Trait for kernel functions used in GPs.
pub trait Kernel: Send + Sync {
    /// Compute the kernel matrix between two sets of points.
    fn compute(&self, x1: &DMatrix<f64>, x2: &DMatrix<f64>) -> DMatrix<f64>;

    /// Compute the kernel value between two vectors.
    fn compute_pair(&self, x1: &[f64], x2: &[f64]) -> f64;

    /// Get the hyperparameters as a vector.
    fn params(&self) -> Vec<f64>;

    /// Set hyperparameters from a vector.
    fn set_params(&mut self, params: &[f64]);

    /// Names of hyperparameters.
    fn param_names(&self) -> Vec<&'static str>;

    /// Clone the kernel.
    fn clone_box(&self) -> Box<dyn Kernel>;
}

impl Clone for Box<dyn Kernel> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

/// Squared Exponential (RBF) kernel: k(x, y) = sigma^2 * exp(-||x-y||^2 / (2*l^2))
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RBFKernel {
    pub length_scale: f64,
    pub variance: f64,
}

impl RBFKernel {
    pub fn new(length_scale: f64, variance: f64) -> Self {
        Self {
            length_scale: length_scale.max(1e-10),
            variance,
        }
    }
}

impl Kernel for RBFKernel {
    fn compute(&self, x1: &DMatrix<f64>, x2: &DMatrix<f64>) -> DMatrix<f64> {
        let n1 = x1.nrows();
        let n2 = x2.nrows();
        let mut k = DMatrix::zeros(n1, n2);
        for i in 0..n1 {
            for j in 0..n2 {
                let r1 = x1.row(i);
                let r2 = x2.row(j);
                let dist: f64 = r1
                    .iter()
                    .zip(r2.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum();
                k[(i, j)] = self.variance * (-dist / (2.0 * self.length_scale.powi(2))).exp();
            }
        }
        k
    }

    fn compute_pair(&self, x1: &[f64], x2: &[f64]) -> f64 {
        let dist: f64 = x1.iter().zip(x2.iter()).map(|(a, b)| (a - b).powi(2)).sum();
        self.variance * (-dist / (2.0 * self.length_scale.powi(2))).exp()
    }

    fn params(&self) -> Vec<f64> {
        vec![self.length_scale, self.variance]
    }

    fn set_params(&mut self, params: &[f64]) {
        if params.len() >= 2 {
            self.length_scale = params[0].max(1e-10);
            self.variance = params[1].max(1e-10);
        }
    }

    fn param_names(&self) -> Vec<&'static str> {
        vec!["length_scale", "variance"]
    }

    fn clone_box(&self) -> Box<dyn Kernel> {
        Box::new(self.clone())
    }
}

/// Matérn 3/2 kernel: k(x, y) = sigma^2 * (1 + sqrt(3)*r/l) * exp(-sqrt(3)*r/l)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Matern32Kernel {
    pub length_scale: f64,
    pub variance: f64,
}

impl Matern32Kernel {
    pub fn new(length_scale: f64, variance: f64) -> Self {
        Self {
            length_scale: length_scale.max(1e-10),
            variance,
        }
    }
}

impl Kernel for Matern32Kernel {
    fn compute(&self, x1: &DMatrix<f64>, x2: &DMatrix<f64>) -> DMatrix<f64> {
        let n1 = x1.nrows();
        let n2 = x2.nrows();
        let sqrt3 = 3.0_f64.sqrt();
        let mut k = DMatrix::zeros(n1, n2);
        for i in 0..n1 {
            for j in 0..n2 {
                let r1 = x1.row(i);
                let r2 = x2.row(j);
                let dist: f64 = r1
                    .iter()
                    .zip(r2.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let arg = sqrt3 * dist / self.length_scale;
                k[(i, j)] = self.variance * (1.0 + arg) * (-arg).exp();
            }
        }
        k
    }

    fn compute_pair(&self, x1: &[f64], x2: &[f64]) -> f64 {
        let dist: f64 = x1.iter().zip(x2.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        let sqrt3 = 3.0_f64.sqrt();
        let arg = sqrt3 * dist / self.length_scale;
        self.variance * (1.0 + arg) * (-arg).exp()
    }

    fn params(&self) -> Vec<f64> {
        vec![self.length_scale, self.variance]
    }

    fn set_params(&mut self, params: &[f64]) {
        if params.len() >= 2 {
            self.length_scale = params[0].max(1e-10);
            self.variance = params[1].max(1e-10);
        }
    }

    fn param_names(&self) -> Vec<&'static str> {
        vec!["length_scale", "variance"]
    }

    fn clone_box(&self) -> Box<dyn Kernel> {
        Box::new(self.clone())
    }
}

/// Matérn 5/2 kernel: k(x, y) = sigma^2 * (1 + sqrt(5)*r/l + 5*r^2/(3*l^2)) * exp(-sqrt(5)*r/l)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Matern52Kernel {
    pub length_scale: f64,
    pub variance: f64,
}

impl Matern52Kernel {
    pub fn new(length_scale: f64, variance: f64) -> Self {
        Self {
            length_scale: length_scale.max(1e-10),
            variance,
        }
    }
}

impl Matern52Kernel {
    fn kernel_value(&self, dist: f64) -> f64 {
        let sqrt5 = 5.0_f64.sqrt();
        let arg = sqrt5 * dist / self.length_scale;
        self.variance * (1.0 + arg + 5.0 * dist.powi(2) / (3.0 * self.length_scale.powi(2))) * (-arg).exp()
    }
}

impl Kernel for Matern52Kernel {
    fn compute(&self, x1: &DMatrix<f64>, x2: &DMatrix<f64>) -> DMatrix<f64> {
        let n1 = x1.nrows();
        let n2 = x2.nrows();
        let mut k = DMatrix::zeros(n1, n2);
        for i in 0..n1 {
            for j in 0..n2 {
                let r1 = x1.row(i);
                let r2 = x2.row(j);
                let dist: f64 = r1
                    .iter()
                    .zip(r2.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                k[(i, j)] = self.kernel_value(dist);
            }
        }
        k
    }

    fn compute_pair(&self, x1: &[f64], x2: &[f64]) -> f64 {
        let dist: f64 = x1.iter().zip(x2.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        self.kernel_value(dist)
    }

    fn params(&self) -> Vec<f64> {
        vec![self.length_scale, self.variance]
    }

    fn set_params(&mut self, params: &[f64]) {
        if params.len() >= 2 {
            self.length_scale = params[0].max(1e-10);
            self.variance = params[1].max(1e-10);
        }
    }

    fn param_names(&self) -> Vec<&'static str> {
        vec!["length_scale", "variance"]
    }

    fn clone_box(&self) -> Box<dyn Kernel> {
        Box::new(self.clone())
    }
}

/// Create a kernel by name.
pub fn create_kernel(name: &str, length_scale: f64, variance: f64) -> Box<dyn Kernel> {
    match name {
        "rbf" => Box::new(RBFKernel::new(length_scale, variance)),
        "matern_3_2" | "matern32" => Box::new(Matern32Kernel::new(length_scale, variance)),
        "matern_5_2" | "matern52" => Box::new(Matern52Kernel::new(length_scale, variance)),
        _ => Box::new(Matern52Kernel::new(length_scale, variance)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rbf_kernel() {
        let k = RBFKernel::new(1.0, 1.0);
        let val = k.compute_pair(&[0.0, 0.0], &[0.0, 0.0]);
        assert!((val - 1.0).abs() < 1e-10);

        let val = k.compute_pair(&[0.0], &[1.0]);
        assert!((val - (-0.5f64).exp()).abs() < 1e-10);
    }

    #[test]
    fn test_matern32() {
        let k = Matern32Kernel::new(1.0, 1.0);
        let val = k.compute_pair(&[0.0], &[0.0]);
        assert!((val - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_matern52() {
        let k = Matern52Kernel::new(1.0, 1.0);
        let val = k.compute_pair(&[0.0], &[0.0]);
        assert!((val - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_create_kernel() {
        let k = create_kernel("rbf", 1.0, 1.0);
        assert_eq!(k.param_names(), vec!["length_scale", "variance"]);

        let k = create_kernel("matern_5_2", 1.0, 1.0);
        assert_eq!(k.param_names(), vec!["length_scale", "variance"]);
    }
}
