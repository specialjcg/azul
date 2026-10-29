use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::tensor::activation::log_softmax;

use crate::{AzulNet, Batch, Prediction};

/// Optimizer settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainConfig {
    /// AdamW step size.
    pub learning_rate: f64,
    /// AdamW decoupled weight decay.
    pub weight_decay: f32,
    /// Weight of the value loss against the policy loss in the objective.
    pub value_weight: f32,
    /// Weight of the margin loss against the policy loss in the objective.
    pub margin_weight: f32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-3,
            weight_decay: 1e-4,
            value_weight: 1.0,
            margin_weight: 0.5,
        }
    }
}

/// Mean losses of one batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Losses {
    /// Cross-entropy between visit shares and predicted move distribution.
    pub policy: f32,
    /// Squared error of the predicted share of the win, averaged over the
    /// seats in play.
    pub value: f32,
    /// Squared error of the predicted margin, over samples that know it.
    pub margin: f32,
}

impl Losses {
    /// Sum of the losses.
    #[must_use]
    pub fn total(&self) -> f32 {
        self.policy + self.value + self.margin
    }

    /// The quantity minimized: the policy loss plus the value and margin
    /// losses scaled by their weights in `config`.
    #[must_use]
    pub fn objective(&self, config: &TrainConfig) -> f32 {
        self.policy + config.value_weight * self.value + config.margin_weight * self.margin
    }
}

/// What [`EarlyStopping::observe`] concludes from one validation loss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Lowest loss so far: keep these weights.
    Improved,
    /// No improvement yet, but within patience.
    Continue,
    /// No improvement for `patience` epochs: stop training.
    Stop,
    /// The loss is not finite: the weights are lost, stop training.
    Diverged,
}

/// Stops training once the watched loss has not improved for `patience`
/// consecutive epochs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarlyStopping {
    patience: usize,
    best: f32,
    stale_epochs: usize,
}

impl EarlyStopping {
    /// Watcher that tolerates `patience` epochs without improvement.
    #[must_use]
    pub const fn new(patience: usize) -> Self {
        Self {
            patience,
            best: f32::INFINITY,
            stale_epochs: 0,
        }
    }

    /// Records the loss of one epoch.
    pub fn observe(&mut self, loss: f32) -> Verdict {
        if !loss.is_finite() {
            return Verdict::Diverged;
        }
        if loss < self.best {
            self.best = loss;
            self.stale_epochs = 0;
            return Verdict::Improved;
        }
        self.stale_epochs += 1;
        if self.stale_epochs >= self.patience {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
}

/// A network with its optimizer state.
pub struct Trainer {
    network: AzulNet,
    optimizer: ModuleOptimizer,
    config: TrainConfig,
}

impl Trainer {
    /// Trainer for `network`, which must live on an autodiff device.
    #[must_use]
    pub fn new(network: AzulNet, config: TrainConfig) -> Self {
        let optimizer = AdamWConfig::new()
            .with_weight_decay(config.weight_decay)
            .init();
        Self {
            network,
            optimizer,
            config,
        }
    }

    /// One optimizer step on `batch`; returns the losses before the step.
    pub fn step(&mut self, batch: Batch) -> Losses {
        let prediction = self
            .network
            .forward(batch.tokens.clone(), batch.token_types.clone());
        let loss = LossTensors::new(prediction, &batch);
        let losses = loss.clone().losses();
        let gradients = (loss.policy
            + loss.value.mul_scalar(self.config.value_weight)
            + loss.margin.mul_scalar(self.config.margin_weight))
        .backward();
        let gradients = GradientsParams::from_grads(gradients, &self.network);
        // Module clones share their parameter storage; the step returns the updated module.
        self.network =
            self.optimizer
                .step(self.config.learning_rate, self.network.clone(), gradients);
        losses
    }

    /// The network being trained.
    #[must_use]
    pub const fn network(&self) -> &AzulNet {
        &self.network
    }
}

/// Losses of `network` on `batch`, without training.
#[must_use]
pub fn evaluate(network: &AzulNet, batch: Batch) -> Losses {
    let prediction = network.forward(batch.tokens.clone(), batch.token_types.clone());
    LossTensors::new(prediction, &batch).losses()
}

/// Share of `batch` whose most likely target move is the network's top move.
#[must_use]
pub fn policy_accuracy(network: &AzulNet, batch: Batch) -> f32 {
    let prediction = network.forward(batch.tokens, batch.token_types);
    let predicted = prediction.policy_logits.argmax(1);
    let expected = batch.policy.argmax(1);
    scalar(predicted.equal(expected).float().mean())
}

/// Soft-target cross-entropy for the policy, squared error for the value
/// and for the known margins.
#[derive(Clone)]
struct LossTensors {
    policy: Tensor<1>,
    value: Tensor<1>,
    margin: Tensor<1>,
}

impl LossTensors {
    fn new(prediction: Prediction, batch: &Batch) -> Self {
        let log_probabilities = log_softmax(prediction.policy_logits, 1);
        let policy = (batch.policy.clone() * log_probabilities)
            .sum_dim(1)
            .mean()
            .neg();
        let seat_count = prediction.seats.clone().sum_dim(1);
        let value = ((prediction.value - batch.value.clone()).powf_scalar(2.0) * prediction.seats)
            .sum_dim(1)
            .div(seat_count)
            .mean();
        let margin = ((prediction.margin - batch.margin.clone()).powf_scalar(2.0)
            * batch.margin_known.clone())
        .sum()
        .div_scalar(batch.margin_count.max(1) as f32);
        Self {
            policy,
            value,
            margin,
        }
    }

    fn losses(self) -> Losses {
        Losses {
            policy: scalar(self.policy),
            value: scalar(self.value),
            margin: scalar(self.margin),
        }
    }
}

fn scalar(tensor: Tensor<1>) -> f32 {
    let values: Vec<f32> = tensor.into_data().try_to_vec().expect("losses are f32");
    values[0]
}

#[cfg(test)]
mod tests {
    use azul_encoding::{MOVE_SLOTS, Sample};

    use super::*;
    use crate::test_support::{SMALL, device, opening_sample};

    fn one_hot(slot: usize) -> Sample {
        let mut sample = opening_sample(1);
        sample.policy = [0.0; MOVE_SLOTS];
        sample.policy[slot] = 1.0;
        sample
    }

    #[test]
    fn objective_weights_the_value_and_margin_losses() {
        let losses = Losses {
            policy: 1.0,
            value: 2.0,
            margin: 4.0,
        };
        let config = TrainConfig {
            value_weight: 0.5,
            margin_weight: 0.25,
            ..TrainConfig::default()
        };

        assert!((losses.objective(&config) - 3.0).abs() < 1e-6);
    }

    #[test]
    fn unknown_margins_cost_nothing() {
        let device = device();
        let network = AzulNet::new(SMALL, &device);
        let mut sample = opening_sample(1);
        sample.margin = None;

        let losses = evaluate(&network, Batch::new(&[sample], &device));

        assert!(losses.margin.abs() < f32::EPSILON);
    }

    #[test]
    fn margin_loss_averages_over_known_margins() {
        let device = device();
        let network = AzulNet::new(SMALL, &device);
        let known = opening_sample(1);
        let mut unknown = known.clone();
        unknown.margin = None;

        let alone = evaluate(&network, Batch::new(std::slice::from_ref(&known), &device));
        let mixed = evaluate(&network, Batch::new(&[known, unknown], &device));

        assert!((alone.margin - mixed.margin).abs() < 1e-6);
        assert!(alone.margin > 0.0);
    }

    #[test]
    fn early_stopping_reports_a_loss_that_is_not_finite_as_diverged() {
        let mut stopping = EarlyStopping::new(2);

        let verdicts = [0.3, f32::NAN].map(|loss| stopping.observe(loss));

        assert_eq!(verdicts, [Verdict::Improved, Verdict::Diverged]);
    }

    #[test]
    fn early_stopping_keeps_improvements_and_stops_after_patience() {
        let mut stopping = EarlyStopping::new(2);

        let verdicts = [0.3, 0.2, 0.25, 0.2, 0.21].map(|loss| stopping.observe(loss));

        assert_eq!(
            verdicts,
            [
                Verdict::Improved,
                Verdict::Improved,
                Verdict::Continue,
                Verdict::Stop,
                Verdict::Stop,
            ]
        );
    }

    #[test]
    fn accuracy_is_the_share_of_targets_on_the_top_move() {
        let device = device();
        let network = AzulNet::new(SMALL, &device);
        let logits: Vec<f32> = network
            .forward(
                Batch::new(&[one_hot(0)], &device).tokens,
                Batch::new(&[one_hot(0)], &device).token_types,
            )
            .policy_logits
            .into_data()
            .try_to_vec()
            .expect("logits are f32");
        // First of the highest logits, as argmax picks it: the absent
        // factories share their logits.
        let top = (0..MOVE_SLOTS).fold(0, |best, slot| {
            if logits[slot] > logits[best] {
                slot
            } else {
                best
            }
        });
        let other = (top + 1) % MOVE_SLOTS;

        let batch = Batch::new(&[one_hot(top), one_hot(other)], &device);

        assert!((policy_accuracy(&network, batch) - 0.5).abs() < 1e-6);
    }

    const STEPS: usize = 60;

    fn small_batch(device: &Device) -> Batch {
        let samples: Vec<_> = (0..8)
            .map(|seed| {
                // One-hot policy and extreme values: a perfect fit has zero loss.
                let mut sample = opening_sample(seed);
                let first_legal = sample.policy.iter().position(|&share| share > 0.0);
                sample.policy = [0.0; MOVE_SLOTS];
                sample.policy[first_legal.expect("openings have legal moves")] = 1.0;
                sample.value = if seed % 2 == 0 {
                    [1.0, 0.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0, 0.0]
                };
                sample.margin = Some(if seed % 2 == 0 { 0.8 } else { -0.8 });
                sample
            })
            .collect();
        Batch::new(&samples, device)
    }

    #[test]
    fn training_fits_a_small_batch() {
        let device = device().autodiff();
        let mut trainer = Trainer::new(AzulNet::new(SMALL, &device), TrainConfig::default());
        let batch = small_batch(&device);
        let before = evaluate(trainer.network(), batch.clone());

        for _ in 0..STEPS {
            trainer.step(batch.clone());
        }

        let after = evaluate(trainer.network(), batch);
        assert!(
            after.total() < before.total() * 0.7,
            "{before:?} -> {after:?}"
        );
    }
}
