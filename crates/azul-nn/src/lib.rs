//! Transformer network predicting move priors and the result of a position.

mod batch;
mod device;
mod evaluator;
mod model;
#[cfg(test)]
mod test_support;
mod train;

pub use batch::Batch;
pub use device::default_device;
pub use evaluator::{LogitBonus, NetworkEvaluator};
pub use model::{AzulNet, ModelConfig, Prediction};
pub use train::{EarlyStopping, Losses, TrainConfig, Trainer, Verdict, evaluate, policy_accuracy};
