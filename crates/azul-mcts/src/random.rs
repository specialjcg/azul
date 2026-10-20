use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::Rng;

/// Uniform index in `0..length`; `length` must not be zero.
pub(crate) fn random_index(rng: &mut ChaCha8Rng, length: usize) -> usize {
    // Modulo bias is negligible: at most a few hundred moves against 2^64.
    let length = length as u64;
    (rng.next_u64() % length) as usize
}
