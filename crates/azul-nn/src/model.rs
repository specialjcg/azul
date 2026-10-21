use azul_encoding::{FEATURE_COUNT, MOVE_SLOTS, MOVES_PER_SOURCE, SOURCE_COUNT, TOKEN_TYPE_COUNT};
use burn::nn::transformer::{
    TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput,
};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, Relu};
use burn::prelude::*;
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
}

/// Token embedding, transformer trunk, and policy and value heads.
#[derive(Module, Debug)]
pub struct AzulNet {
    feature_projection: Linear,
    token_type_embedding: Embedding,
    trunk: TransformerEncoder,
    policy_head: Linear,
    value_hidden: Linear,
    value_output: Linear,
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
        let value = sigmoid(self.value_output.forward(hidden));
        Prediction {
            policy_logits,
            value,
        }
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
