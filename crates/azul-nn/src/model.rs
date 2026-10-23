use azul_encoding::{FEATURE_COUNT, MOVE_SLOTS, MOVES_PER_SOURCE, SOURCE_COUNT, TOKEN_TYPE_COUNT};
use burn::nn::transformer::{
    TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput,
};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, Relu};
use std::path::Path;

use burn::prelude::*;
use burn::store::{ModuleRecord, RecordError};
use burn::tensor::Bytes;
use burn::tensor::activation::sigmoid;

/// Feed-forward width of each transformer layer, relative to the token width.
const FEED_FORWARD_RATIO: usize = 4;

/// Network size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelConfig {
    /// Width of every token embedding.
    pub width: usize,
    /// Transformer layers.
    pub layers: usize,
    /// Attention heads per layer; must divide `width`.
    pub heads: usize,
    /// Dropout rate in the trunk, only active on an autodiff device.
    pub dropout: f64,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            width: 128,
            layers: 4,
            heads: 4,
            dropout: 0.0,
        }
    }
}

/// Network outputs for a batch.
#[derive(Debug, Clone)]
pub struct Prediction {
    /// Unnormalized move scores, `[batch, MOVE_SLOTS]`.
    pub policy_logits: Tensor<2>,
    /// Win probability of the player to move, `[batch, 1]`.
    pub value: Tensor<2>,
    /// Final score difference for the player to move, squashed into
    /// `-1..=1` as [`azul_encoding::margin_target`] does, `[batch, 1]`.
    pub margin: Tensor<2>,
}

/// Token embedding, transformer trunk, and policy, value and margin heads;
/// the margin head shares the value head's hidden layer.
#[derive(Module, Debug)]
pub struct AzulNet {
    feature_projection: Linear,
    token_type_embedding: Embedding,
    trunk: TransformerEncoder,
    policy_head: Linear,
    value_hidden: Linear,
    value_output: Linear,
    /// Always present, except while loading weights saved without it.
    margin_output: Option<Linear>,
    activation: Relu,
}

impl AzulNet {
    /// Network with fresh weights on `device`.
    #[must_use]
    pub fn new(config: ModelConfig, device: &Device) -> Self {
        let trunk = TransformerEncoderConfig::new(
            config.width,
            FEED_FORWARD_RATIO * config.width,
            config.heads,
            config.layers,
        )
        .with_dropout(config.dropout)
        .with_norm_first(true);
        Self {
            feature_projection: LinearConfig::new(FEATURE_COUNT, config.width).init(device),
            token_type_embedding: EmbeddingConfig::new(TOKEN_TYPE_COUNT, config.width).init(device),
            trunk: trunk.init(device),
            policy_head: LinearConfig::new(config.width, MOVES_PER_SOURCE).init(device),
            value_hidden: LinearConfig::new(config.width, config.width).init(device),
            value_output: LinearConfig::new(config.width, 1).init(device),
            margin_output: Some(LinearConfig::new(config.width, 1).init(device)),
            activation: Relu::new(),
        }
    }

    /// Predicts from `tokens` `[batch, TOKEN_COUNT, FEATURE_COUNT]` and the
    /// matching token roles `[batch, TOKEN_COUNT]`.
    pub fn forward(&self, tokens: Tensor<3>, token_types: Tensor<2, Int>) -> Prediction {
        let embedded = self.feature_projection.forward(tokens)
            + self.token_type_embedding.forward(token_types);
        let encoded = self.trunk.forward(TransformerEncoderInput::new(embedded));
        let [batch_size, _, width] = encoded.dims();

        // Sources come first (factories, then center), in move-slot order.
        let sources = encoded.clone().slice(s![.., 0..SOURCE_COUNT, ..]);
        let policy_logits = self
            .policy_head
            .forward(sources)
            .reshape([batch_size, MOVE_SLOTS]);

        let pooled = encoded.mean_dim(1).reshape([batch_size, width]);
        let hidden = self.activation.forward(self.value_hidden.forward(pooled));
        let value = sigmoid(self.value_output.forward(hidden.clone()));
        let margin = self
            .margin_output
            .as_ref()
            .expect("networks carry a margin head")
            .forward(hidden)
            .tanh();
        Prediction {
            policy_logits,
            value,
            margin,
        }
    }

    /// Loads weights saved by training. Weights saved before the margin head
    /// existed load too, the margin head keeping its fresh weights.
    ///
    /// # Errors
    ///
    /// Fails when the file is missing or matches neither shape.
    pub fn load_weights(self, path: &Path) -> Result<Self, RecordError> {
        self.load_record(ModuleRecord::load(path)?)
    }

    /// Same as [`Self::load_weights`], from the bytes of a saved file.
    ///
    /// # Errors
    ///
    /// Fails when the bytes are not a weights file of either shape.
    pub fn load_weight_bytes(self, bytes: Vec<u8>) -> Result<Self, RecordError> {
        self.load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(bytes))?)
    }

    fn load_record(self, record: ModuleRecord) -> Result<Self, RecordError> {
        let fresh_margin = self.margin_output.clone();
        self.clone()
            .try_load_record(record.clone())
            .or_else(|error| {
                Self {
                    margin_output: None,
                    ..self
                }
                .try_load_record(record)
                .map(|network| Self {
                    margin_output: fresh_margin,
                    ..network
                })
                .map_err(|_| error)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Batch;
    use crate::test_support::{SMALL, device, opening_sample};

    const FIRST_FACTORY: usize = 0;
    const SECOND_FACTORY: usize = 1;

    fn predict(samples: &[azul_encoding::Sample]) -> Prediction {
        let device = device();
        let batch = Batch::new(samples, &device);
        AzulNet::new(SMALL, &device).forward(batch.tokens, batch.token_types)
    }

    fn floats(tensor: Tensor<2>) -> Vec<f32> {
        tensor.into_data().try_to_vec().expect("tensor holds f32")
    }

    #[test]
    fn predicts_one_logit_per_move_slot_and_one_value() {
        let prediction = predict(&[opening_sample(1), opening_sample(2)]);

        assert_eq!(prediction.policy_logits.dims(), [2, MOVE_SLOTS]);
        assert_eq!(prediction.value.dims(), [2, 1]);
    }

    #[test]
    fn value_is_a_probability() {
        let values = floats(predict(&[opening_sample(3)]).value);

        assert!(values.iter().all(|value| (0.0..=1.0).contains(value)));
    }

    #[test]
    fn margin_is_bounded() {
        let margins = floats(predict(&[opening_sample(3), opening_sample(4)]).margin);

        assert_eq!(margins.len(), 2);
        assert!(margins.iter().all(|margin| (-1.0..=1.0).contains(margin)));
    }

    fn weights_file(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("azul-nn-{}-{name}.bpk", std::process::id()))
    }

    fn values(network: &AzulNet, device: &Device) -> Vec<f32> {
        let batch = Batch::new(&[opening_sample(6)], device);
        floats(network.forward(batch.tokens, batch.token_types).value)
    }

    #[test]
    fn saved_weights_load_back() {
        let device = device();
        let saved = AzulNet::new(SMALL, &device);
        let path = weights_file("full");
        saved.clone().save_file(&path).expect("saving succeeds");

        let loaded = AzulNet::new(SMALL, &device).load_weights(&path);
        let loaded_values = loaded.map(|network| values(&network, &device));
        std::fs::remove_file(&path).ok();

        assert_eq!(
            loaded_values.expect("weights match"),
            values(&saved, &device)
        );
    }

    #[test]
    fn saved_weights_load_back_from_bytes() {
        let device = device();
        let saved = AzulNet::new(SMALL, &device);
        let path = weights_file("bytes");
        saved.clone().save_file(&path).expect("saving succeeds");
        let bytes = std::fs::read(&path).expect("file was saved");
        std::fs::remove_file(&path).ok();

        let loaded = AzulNet::new(SMALL, &device).load_weight_bytes(bytes);

        assert_eq!(
            values(&loaded.expect("weights match"), &device),
            values(&saved, &device)
        );
    }

    #[test]
    fn weights_without_margin_head_load_with_a_fresh_one() {
        let device = device();
        let saved = AzulNet::new(SMALL, &device);
        let path = weights_file("old");
        AzulNet {
            margin_output: None,
            ..saved.clone()
        }
        .save_file(&path)
        .expect("saving succeeds");

        let loaded = AzulNet::new(SMALL, &device)
            .load_weights(&path)
            .map(|network| (values(&network, &device), network.margin_output.is_some()));
        std::fs::remove_file(&path).ok();

        let (loaded_values, has_margin_head) = loaded.expect("old weights load");
        assert_eq!(loaded_values, values(&saved, &device));
        assert!(has_margin_head);
    }

    #[test]
    fn weights_of_another_shape_do_not_load() {
        let device = device();
        let path = weights_file("other");
        AzulNet::new(
            ModelConfig {
                width: 2 * SMALL.width,
                ..SMALL
            },
            &device,
        )
        .save_file(&path)
        .expect("saving succeeds");

        let loaded = AzulNet::new(SMALL, &device).load_weights(&path);
        std::fs::remove_file(&path).ok();

        assert!(loaded.is_err());
    }

    #[test]
    fn swapping_two_factories_swaps_their_move_scores() {
        let device = device();
        let network = AzulNet::new(SMALL, &device);
        let original = opening_sample(4);
        let mut swapped = original.clone();
        swapped.position.tokens.swap(FIRST_FACTORY, SECOND_FACTORY);
        let batch = Batch::new(&[original, swapped], &device);

        let logits = floats(
            network
                .forward(batch.tokens, batch.token_types)
                .policy_logits,
        );

        let (original_logits, swapped_logits) = logits.split_at(MOVE_SLOTS);
        let block = |logits: &[f32], factory: usize| {
            logits[factory * MOVES_PER_SOURCE..(factory + 1) * MOVES_PER_SOURCE].to_vec()
        };
        for (left, right) in block(original_logits, FIRST_FACTORY)
            .iter()
            .zip(block(swapped_logits, SECOND_FACTORY))
        {
            assert!((left - right).abs() < 1e-4, "{left} vs {right}");
        }
    }

    const DROPPING: ModelConfig = ModelConfig {
        dropout: 0.5,
        ..SMALL
    };

    fn values_twice(device: &Device) -> (Vec<f32>, Vec<f32>) {
        let network = AzulNet::new(DROPPING, device);
        let batch = Batch::new(&[opening_sample(5)], device);
        let once = network.forward(batch.tokens.clone(), batch.token_types.clone());
        let twice = network.forward(batch.tokens, batch.token_types);
        (floats(once.policy_logits), floats(twice.policy_logits))
    }

    #[test]
    fn dropout_leaves_inference_deterministic() {
        let (once, twice) = values_twice(&device());

        assert_eq!(once, twice);
    }

    #[test]
    fn dropout_perturbs_training_passes() {
        let (once, twice) = values_twice(&device().autodiff());

        assert_ne!(once, twice);
    }
}
