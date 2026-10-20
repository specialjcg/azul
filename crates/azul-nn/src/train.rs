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
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-3,
            weight_decay: 1e-4,
        }
    }
}

/// Mean losses of one batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Losses {
    /// Cross-entropy between visit shares and predicted move distribution.
    pub policy: f32,
    /// Squared error of the predicted win probability.
    pub value: f32,
}

impl Losses {
    /// Sum of both losses, the quantity minimized.
    #[must_use]
    pub fn total(&self) -> f32 {
        self.policy + self.value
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
        let (policy_loss, value_loss) = loss_tensors(prediction, &batch);
        let losses = to_losses(policy_loss.clone(), value_loss.clone());
        let gradients = (policy_loss + value_loss).backward();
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
    let (policy_loss, value_loss) = loss_tensors(prediction, &batch);
    to_losses(policy_loss, value_loss)
}

/// Share of `batch` whose most likely target move is the network's top move.
#[must_use]
pub fn policy_accuracy(network: &AzulNet, batch: Batch) -> f32 {
    let prediction = network.forward(batch.tokens, batch.token_types);
    let predicted = prediction.policy_logits.argmax(1);
    let expected = batch.policy.argmax(1);
    scalar(predicted.equal(expected).float().mean())
}

/// Soft-target cross-entropy for the policy, squared error for the value.
fn loss_tensors(prediction: Prediction, batch: &Batch) -> (Tensor<1>, Tensor<1>) {
    let log_probabilities = log_softmax(prediction.policy_logits, 1);
    let policy_loss = (batch.policy.clone() * log_probabilities)
        .sum_dim(1)
        .mean()
        .neg();
    let value_loss = (prediction.value - batch.value.clone())
        .powf_scalar(2.0)
        .mean();
    (policy_loss, value_loss)
}

fn to_losses(policy_loss: Tensor<1>, value_loss: Tensor<1>) -> Losses {
    Losses {
        policy: scalar(policy_loss),
        value: scalar(value_loss),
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
        let top = (0..MOVE_SLOTS)
            .max_by(|&left, &right| logits[left].total_cmp(&logits[right]))
            .expect("slots exist");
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
                sample.value = if seed % 2 == 0 { 1.0 } else { 0.0 };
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
