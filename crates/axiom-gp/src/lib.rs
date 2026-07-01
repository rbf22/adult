//! axiom-gp: Gaussian Process implementation with kernels, fitting, and acquisition functions.

mod kernel;
mod gp;
mod acquisition;

pub use kernel::{Kernel, RBFKernel, Matern32Kernel, Matern52Kernel};
pub use gp::{GPRegressor, GPPrediction};
pub use acquisition::{AcquisitionFunction, ExpectedImprovement, UpperConfidenceBound};
