//! Binary shards of training samples: a small header, then fixed-size
//! little-endian `f32` records (tokens, policy target, value target, and
//! since format 2 the margin target, `NaN` when unknown).

use std::io::{self, Read, Write};

use thiserror::Error;

use crate::{FEATURE_COUNT, MOVE_SLOTS, Position, TOKEN_COUNT};

const MAGIC: [u8; 4] = *b"AZUL";
const FORMAT_VERSION: u32 = 2;
/// Format without the margin target, still read.
const FORMAT_WITHOUT_MARGIN: u32 = 1;
const TOKEN_FLOATS: usize = TOKEN_COUNT * FEATURE_COUNT;
const FLOATS_WITHOUT_MARGIN: usize = TOKEN_FLOATS + MOVE_SLOTS + 1;
const FLOATS_PER_SAMPLE: usize = FLOATS_WITHOUT_MARGIN + 1;
const FLOAT_BYTES: usize = size_of::<f32>();
/// Upper bound on samples preallocated from a header, against corrupt counts.
const PREALLOCATION_LIMIT: usize = 1 << 16;
/// Dimensions a reader must agree on, in header order.
const DIMENSIONS: [u32; 4] = [
    FORMAT_VERSION,
    TOKEN_COUNT as u32,
    FEATURE_COUNT as u32,
    MOVE_SLOTS as u32,
];

/// One training example.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// Position seen by the player to move.
    pub position: Position,
    /// Target share of every move slot: sums to 1, or is all zero for a
    /// sample that teaches the value only.
    pub policy: [f32; MOVE_SLOTS],
    /// Expected result for the player to move, from 0 (loss) to 1 (win):
    /// the final result, or since gen4 its mean with the search's value.
    pub value: f32,
    /// Final score difference for the player to move, squashed into
    /// `-1..=1`; unknown for samples written before format 2.
    pub margin: Option<f32>,
}

/// Why a shard could not be read.
#[derive(Debug, Error)]
pub enum ShardError {
    /// Underlying read failure, including a truncated shard.
    #[error("cannot read shard")]
    Io(#[from] io::Error),
    /// Not a shard, or written by an incompatible encoding.
    #[error(
        "not an azul shard of format {FORMAT_WITHOUT_MARGIN} or {FORMAT_VERSION} with matching dimensions"
    )]
    Incompatible,
}

/// Writes `samples` as one shard.
///
/// # Errors
///
/// Returns the writer's I/O error.
pub fn write_samples(mut writer: impl Write, samples: &[Sample]) -> io::Result<()> {
    writer.write_all(&MAGIC)?;
    for dimension in DIMENSIONS {
        writer.write_all(&dimension.to_le_bytes())?;
    }
    writer.write_all(&(samples.len() as u64).to_le_bytes())?;
    let mut record = Vec::with_capacity(FLOATS_PER_SAMPLE * FLOAT_BYTES);
    for sample in samples {
        record.clear();
        let floats = sample.position.tokens.as_flattened().iter();
        let targets = [sample.value, sample.margin.unwrap_or(f32::NAN)];
        for value in floats.chain(&sample.policy).chain(&targets) {
            record.extend_from_slice(&value.to_le_bytes());
        }
        writer.write_all(&record)?;
    }
    Ok(())
}

/// Reads every sample of a shard.
///
/// # Errors
///
/// Returns [`ShardError::Incompatible`] for a foreign or unknown header and
/// [`ShardError::Io`] for read failures or truncation.
pub fn read_samples(mut reader: impl Read) -> Result<Vec<Sample>, ShardError> {
    let mut magic = [0; MAGIC.len()];
    reader.read_exact(&mut magic)?;
    if magic != MAGIC {
        return Err(ShardError::Incompatible);
    }
    let floats_per_sample = match read_u32(&mut reader)? {
        FORMAT_VERSION => FLOATS_PER_SAMPLE,
        FORMAT_WITHOUT_MARGIN => FLOATS_WITHOUT_MARGIN,
        _ => return Err(ShardError::Incompatible),
    };
    for expected in &DIMENSIONS[1..] {
        if read_u32(&mut reader)? != *expected {
            return Err(ShardError::Incompatible);
        }
    }
    let count = usize::try_from(read_u64(&mut reader)?).map_err(|_| ShardError::Incompatible)?;
    let mut samples = Vec::with_capacity(count.min(PREALLOCATION_LIMIT));
    let mut record = vec![0; floats_per_sample * FLOAT_BYTES];
    for _ in 0..count {
        reader.read_exact(&mut record)?;
        samples.push(parse_record(&record));
    }
    Ok(samples)
}

fn parse_record(record: &[u8]) -> Sample {
    let mut floats = record
        .chunks_exact(FLOAT_BYTES)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("chunks have four bytes")));
    let mut position = Position {
        tokens: [[0.0; FEATURE_COUNT]; TOKEN_COUNT],
    };
    for (slot, value) in position
        .tokens
        .as_flattened_mut()
        .iter_mut()
        .zip(&mut floats)
    {
        *slot = value;
    }
    let mut policy = [0.0; MOVE_SLOTS];
    for (slot, value) in policy.iter_mut().zip(&mut floats) {
        *slot = value;
    }
    let value = floats.next().expect("records hold the value");
    let margin = floats.next().filter(|margin| !margin.is_nan());
    Sample {
        position,
        policy,
        value,
        margin,
    }
}

fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; size_of::<u32>()];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0; size_of::<u64>()];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(seed: f32) -> Sample {
        let mut position = Position {
            tokens: [[0.0; FEATURE_COUNT]; TOKEN_COUNT],
        };
        position.tokens[3][7] = seed;
        let mut policy = [0.0; MOVE_SLOTS];
        policy[42] = 1.0;
        Sample {
            position,
            policy,
            value: seed / 10.0,
            margin: Some(-seed / 20.0),
        }
    }

    fn shard(samples: &[Sample]) -> Vec<u8> {
        let mut bytes = Vec::new();
        write_samples(&mut bytes, samples).expect("writing to memory succeeds");
        bytes
    }

    #[test]
    fn samples_round_trip() {
        let samples = vec![sample(1.0), sample(2.0)];
        let mut bytes = Vec::new();

        write_samples(&mut bytes, &samples).expect("writing to memory succeeds");

        assert_eq!(
            read_samples(bytes.as_slice()).expect("shard is valid"),
            samples
        );
    }

    #[test]
    fn unknown_margin_round_trips() {
        let samples = vec![Sample {
            margin: None,
            ..sample(1.0)
        }];

        assert_eq!(
            read_samples(shard(&samples).as_slice()).expect("shard is valid"),
            samples
        );
    }

    #[test]
    fn format_one_shards_have_no_margin() {
        let samples = vec![sample(1.0), sample(2.0)];
        let mut bytes = shard(&samples);
        bytes[MAGIC.len()..MAGIC.len() + 4].copy_from_slice(&FORMAT_WITHOUT_MARGIN.to_le_bytes());
        let header = bytes.len() - samples.len() * FLOATS_PER_SAMPLE * FLOAT_BYTES;
        let old_records: Vec<u8> = bytes[header..]
            .chunks_exact(FLOATS_PER_SAMPLE * FLOAT_BYTES)
            .flat_map(|record| &record[..FLOATS_WITHOUT_MARGIN * FLOAT_BYTES])
            .copied()
            .collect();
        bytes.truncate(header);
        bytes.extend(old_records);

        let read = read_samples(bytes.as_slice()).expect("format 1 is still read");

        assert_eq!(read.len(), 2);
        assert!(read.iter().all(|sample| sample.margin.is_none()));
        assert!((read[1].value - samples[1].value).abs() < f32::EPSILON);
    }

    #[test]
    fn foreign_file_is_incompatible() {
        let result = read_samples(b"PNG\x00\x00\x00\x00\x00".as_slice());

        assert!(matches!(result, Err(ShardError::Incompatible)));
    }

    #[test]
    fn truncated_shard_is_an_io_error() {
        let mut bytes = Vec::new();
        write_samples(&mut bytes, &[sample(1.0)]).expect("writing to memory succeeds");
        bytes.truncate(bytes.len() - 1);

        assert!(matches!(
            read_samples(bytes.as_slice()),
            Err(ShardError::Io(_))
        ));
    }
}
