use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::Rng;

/// Uniform index in `0..length`; `length` must not be zero.
pub(crate) fn random_index(rng: &mut ChaCha8Rng, length: usize) -> usize {
    // Modulo bias is negligible: at most a few hundred moves against 2^64.
    let length = length as u64;
    (rng.next_u64() % length) as usize
}

/// Uniform number in `0.0..1.0`.
pub(crate) fn random_unit(rng: &mut ChaCha8Rng) -> f64 {
    const MANTISSA_BITS: u32 = 53;
    let mantissa = rng.next_u64() >> (u64::BITS - MANTISSA_BITS);
    mantissa as f64 / (1_u64 << MANTISSA_BITS) as f64
}
