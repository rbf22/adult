//! Acquisition functions for Bayesian optimization.

/// Trait for acquisition functions.
pub trait AcquisitionFunction: Send + Sync {
    /// Evaluate the acquisition function for a set of predictions.
    fn evaluate(&self, mean: &[f64], std: &[f64]) -> Vec<f64>;
}

/// Expected Improvement: EI(x) = (mu - f_best) * Φ(z) + σ * φ(z)
/// where z = (mu - f_best) / σ
pub struct ExpectedImprovement {
    pub best_so_far: f64,
}

impl ExpectedImprovement {
    pub fn new(best_so_far: f64) -> Self {
        Self { best_so_far }
    }
}

impl AcquisitionFunction for ExpectedImprovement {
    fn evaluate(&self, mean: &[f64], std: &[f64]) -> Vec<f64> {
        mean.iter()
            .zip(std.iter())
            .map(|(mu, sigma)| {
                if *sigma < 1e-10 {
                    return 0.0;
                }
                let improvement = mu - self.best_so_far;
                let z = improvement / sigma;
                let cdf = normal_cdf(z);
                let pdf = normal_pdf(z);
                improvement * cdf + sigma * pdf
            })
            .collect()
    }
}

/// Upper Confidence Bound: UCB(x) = mu + beta * sigma
pub struct UpperConfidenceBound {
    pub beta: f64,
}

impl UpperConfidenceBound {
    pub fn new(beta: f64) -> Self {
        Self { beta }
    }
}

impl AcquisitionFunction for UpperConfidenceBound {
    fn evaluate(&self, mean: &[f64], std: &[f64]) -> Vec<f64> {
        mean.iter()
            .zip(std.iter())
            .map(|(mu, sigma)| mu + self.beta * sigma)
            .collect()
    }
}

/// Standard normal CDF.
fn normal_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

/// Standard normal PDF.
fn normal_pdf(x: f64) -> f64 {
    let coeff = 1.0 / (std::f64::consts::SQRT_2 * std::f64::consts::PI.sqrt());
    coeff * (-0.5 * x * x).exp()
}

/// Error function approximation (Abramowitz & Stegun 7.1.26).
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t
        * (-x * x).exp();
    if x >= 0.0 { y } else { -y }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ei() {
        let ei = ExpectedImprovement::new(0.5);
        let vals = ei.evaluate(&[1.0, 0.0], &[0.5, 0.5]);
        assert!(vals[0] > 0.0); // mu > best → positive EI
        assert!(vals[1] > 0.0); // Still positive due to σ term
    }

    #[test]
    fn test_ei_zero_sigma() {
        let ei = ExpectedImprovement::new(0.5);
        let vals = ei.evaluate(&[1.0], &[0.0]);
        assert!((vals[0] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_ucb() {
        let ucb = UpperConfidenceBound::new(2.0);
        let vals = ucb.evaluate(&[1.0, 0.5], &[0.5, 0.3]);
        assert!((vals[0] - 2.0).abs() < 1e-10); // 1.0 + 2.0 * 0.5
        assert!((vals[1] - 1.1).abs() < 1e-10); // 0.5 + 2.0 * 0.3
    }
}
