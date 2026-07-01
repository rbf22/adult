//! Candidate scoring: compute acquisition function values for candidates.

use rayon::prelude::*;

/// A scored candidate: index and acquisition value.
#[derive(Debug, Clone)]
pub struct CandidateScore {
    pub index: usize,
    pub score: f64,
}

/// Score candidates by a simple acquisition function.
/// This is a placeholder — the actual GP-based scoring is in axiom-gp.
///
/// `predictions` and `uncertainties` are parallel arrays of posterior mean and std.
/// `acquisition` is one of "ei", "ucb", "poi".
/// `best_so_far` is the best observed value (for EI/POI).
/// `exploration_weight` is the beta for UCB.
pub fn score_candidates(
    predictions: &[f64],
    uncertainties: &[f64],
    acquisition: &str,
    best_so_far: f64,
    exploration_weight: f64,
) -> Vec<CandidateScore> {
    assert_eq!(predictions.len(), uncertainties.len());

    let scores: Vec<CandidateScore> = (0..predictions.len())
        .into_par_iter()
        .map(|i| {
            let mu = predictions[i];
            let sigma = uncertainties[i];
            let score = match acquisition {
                "ei" => expected_improvement(mu, sigma, best_so_far),
                "ucb" => mu + exploration_weight * sigma,
                "poi" => probability_of_improvement(mu, sigma, best_so_far),
                _ => mu, // fallback to posterior mean
            };
            CandidateScore {
                index: i,
                score,
            }
        })
        .collect();

    scores
}

/// Expected Improvement acquisition function.
fn expected_improvement(mu: f64, sigma: f64, best_so_far: f64) -> f64 {
    if sigma < 1e-10 {
        return 0.0;
    }
    let improvement = mu - best_so_far;
    let z = improvement / sigma;
    let cdf = normal_cdf(z);
    let pdf = normal_pdf(z);
    improvement * cdf + sigma * pdf
}

/// Probability of Improvement acquisition function.
fn probability_of_improvement(mu: f64, sigma: f64, best_so_far: f64) -> f64 {
    if sigma < 1e-10 {
        return if mu > best_so_far { 1.0 } else { 0.0 };
    }
    let z = (mu - best_so_far) / sigma;
    normal_cdf(z)
}

/// Standard normal CDF (approximation via error function).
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
    if x >= 0.0 {
        y
    } else {
        -y
    }
}

/// Select top-k candidates by score (descending).
#[allow(dead_code)]
pub fn top_k(scores: Vec<CandidateScore>, k: usize) -> Vec<CandidateScore> {
    let mut sorted = scores;
    sorted.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    sorted.truncate(k);
    sorted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_expected_improvement() {
        // EI should be 0 when sigma is 0
        let ei = expected_improvement(1.0, 0.0, 0.5);
        assert!((ei - 0.0).abs() < 1e-10);

        // EI should be positive when mu > best
        let ei = expected_improvement(1.0, 0.5, 0.5);
        assert!(ei > 0.0);
    }

    #[test]
    fn test_probability_of_improvement() {
        let poi = probability_of_improvement(1.0, 0.0, 0.5);
        assert!((poi - 1.0).abs() < 1e-10);

        let poi = probability_of_improvement(0.0, 0.0, 0.5);
        assert!((poi - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_score_candidates_ei() {
        let preds = vec![1.0, 0.5, 0.8];
        let stds = vec![0.5, 0.3, 0.4];
        let scores = score_candidates(&preds, &stds, "ei", 0.5, 0.1);
        assert_eq!(scores.len(), 3);
        // Highest prediction should generally have highest EI
        assert_eq!(scores[0].index, 0);
    }

    #[test]
    fn test_top_k() {
        let scores = vec![
            CandidateScore { index: 0, score: 0.5 },
            CandidateScore { index: 1, score: 1.0 },
            CandidateScore { index: 2, score: 0.8 },
        ];
        let top = top_k(scores, 2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].index, 1);
        assert_eq!(top[1].index, 2);
    }
}
