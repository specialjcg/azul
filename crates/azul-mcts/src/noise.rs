//! Dirichlet noise mixed into the root priors, so that self-play explores
//! moves the network does not favour yet.

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::Rng;

/// Share of noise and how it spreads over the root moves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootNoise {
    /// Dirichlet concentration: below 1, the noise favours a few moves.
    pub concentration: f64,
    /// Weight of the noise against the priors, from 0 to 1.
    pub fraction: f32,
}

impl RootNoise {
    /// AlphaZero's chess setting.
    pub const ALPHA_ZERO: Self = Self {
        concentration: 0.3,
        fraction: 0.25,
    };

    /// `priors` blended with a fresh Dirichlet draw.
    #[must_use]
    pub fn mix(&self, priors: &[f32], rng: &mut ChaCha8Rng) -> Vec<f32> {
        let noise = dirichlet(self.concentration, priors.len(), rng);
        priors
            .iter()
            .zip(noise)
            .map(|(&prior, share)| {
                #[allow(clippy::cast_possible_truncation)]
                let share = share as f32;
                (1.0 - self.fraction) * prior + self.fraction * share
            })
            .collect()
    }
}

/// 2^32, to map a `u32` onto the unit interval.
const U32_RANGE: f64 = 4_294_967_296.0;

/// A point of the simplex of dimension `count`, drawn uniformly when
/// `concentration` is 1.
fn dirichlet(concentration: f64, count: usize, rng: &mut ChaCha8Rng) -> Vec<f64> {
    let draws: Vec<f64> = (0..count).map(|_| gamma(concentration, rng)).collect();
    let total: f64 = draws.iter().sum();
    if total <= 0.0 {
        return draws;
    }
    draws.into_iter().map(|draw| draw / total).collect()
}

/// A Gamma(`shape`, 1) draw, by Marsaglia and Tsang; shapes below 1 are
/// boosted to `shape + 1` and scaled back by `U^(1/shape)`.
fn gamma(shape: f64, rng: &mut ChaCha8Rng) -> f64 {
    if shape < 1.0 {
        return gamma(shape + 1.0, rng) * open_uniform(rng).powf(shape.recip());
    }
    let offset = shape - 1.0 / 3.0;
    let spread = (9.0 * offset).sqrt().recip();
    loop {
        let normal = standard_normal(rng);
        let cube_root = 1.0 + spread * normal;
        if cube_root <= 0.0 {
            continue;
        }
        let candidate = cube_root.powi(3);
        let squared = normal * normal;
        if open_uniform(rng).ln() < 0.5 * squared + offset * (1.0 - candidate + candidate.ln()) {
            return offset * candidate;
        }
    }
}

/// A standard normal draw, by Box and Muller.
fn standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let radius = (-2.0 * open_uniform(rng).ln()).sqrt();
    radius * (std::f64::consts::TAU * open_uniform(rng)).cos()
}

/// Uniform on (0, 1], so that its logarithm is finite.
fn open_uniform(rng: &mut ChaCha8Rng) -> f64 {
    (f64::from(rng.next_u32()) + 1.0) / U32_RANGE
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::rand_core::SeedableRng;

    const DRAWS: u32 = 20_000;

    fn rng() -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(7)
    }

    fn mean_of_gamma(shape: f64) -> f64 {
        let mut generator = rng();
        (0..DRAWS)
            .map(|_| gamma(shape, &mut generator))
            .sum::<f64>()
            / f64::from(DRAWS)
    }

    #[test]
    fn gamma_mean_is_its_shape() {
        for shape in [0.3, 1.0, 2.5] {
            let mean = mean_of_gamma(shape);
            assert!(
                (mean - shape).abs() < 0.05 * shape.max(1.0),
                "{shape}: {mean}"
            );
        }
    }

    #[test]
    fn dirichlet_draws_a_point_of_the_simplex() {
        let point = dirichlet(0.3, 12, &mut rng());

        assert_eq!(point.len(), 12);
        assert!(point.iter().all(|&share| share >= 0.0));
        assert!((point.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn mixed_priors_stay_a_distribution() {
        let priors = [0.7, 0.2, 0.1];

        let mixed = RootNoise::ALPHA_ZERO.mix(&priors, &mut rng());

        assert_eq!(mixed.len(), priors.len());
        assert!((mixed.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert_ne!(mixed, priors);
    }

    #[test]
    fn no_fraction_keeps_the_priors() {
        let silent = RootNoise {
            fraction: 0.0,
            ..RootNoise::ALPHA_ZERO
        };

        assert_eq!(silent.mix(&[0.5, 0.5], &mut rng()), [0.5, 0.5]);
    }
}
