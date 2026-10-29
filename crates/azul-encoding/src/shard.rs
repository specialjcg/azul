//! Binary shards of training samples: a small header, then fixed-size
//! little-endian `f32` records (tokens, policy target, one value target per
//! seat, and the margin target, `NaN` when unknown). Shards of formats 1 and
//! 2, written for two players, are converted as they are read.

use std::io::{self, Read, Write};

use azul_engine::MAX_PLAYER_COUNT;
use thiserror::Error;

use crate::legacy::{self, LEGACY_MOVE_SLOTS, LEGACY_TOKEN_COUNT};
use crate::{FEATURE_COUNT, MOVE_SLOTS, Position, TOKEN_COUNT};

const MAGIC: [u8; 4] = *b"AZUL";
const FORMAT_VERSION: u32 = 3;
/// Two-player format with the margin target, still read.
const FORMAT_WITH_MARGIN: u32 = 2;
/// Two-player format without the margin target, still read.
const FORMAT_WITHOUT_MARGIN: u32 = 1;
const FLOAT_BYTES: usize = size_of::<f32>();
/// Upper bound on samples preallocated from a header, against corrupt counts.
const PREALLOCATION_LIMIT: usize = 1 << 16;

/// One training example.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// Position seen by the player to move.
    pub position: Position,
    /// Target share of every move slot: sums to 1, or is all zero for a
    /// sample that teaches the value only.
    pub policy: [f32; MOVE_SLOTS],
    /// Expected share of the win of every seat, the player to move first
    /// (see [`seats`](crate::seats)), zero for seats out of play: the final
    /// result, or since gen4 its mean with the search's value.
    pub value: [f32; MAX_PLAYER_COUNT],
    /// Final score difference for the player to move against the best other
    /// player, squashed into `-1..=1`; unknown for samples of format 1.
    pub margin: Option<f32>,
}

/// Why a shard could not be read.
#[derive(Debug, Error)]
pub enum ShardError {
    /// Underlying read failure, including a truncated shard.
    #[error("cannot read shard")]
    Io(#[from] io::Error),
    /// Not a shard, or written by an incompatible encoding.
    #[error("not an azul shard of format 1 to {FORMAT_VERSION} with matching dimensions")]
    Incompatible,
}

/// Record layout of one shard format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    tokens: usize,
    slots: usize,
    values: usize,
    has_margin: bool,
}

impl Layout {
    const CURRENT: Self = Self {
        tokens: TOKEN_COUNT,
        slots: MOVE_SLOTS,
        values: MAX_PLAYER_COUNT,
        has_margin: true,
    };

    fn of_format(version: u32) -> Option<Self> {
        let legacy = Self {
            tokens: LEGACY_TOKEN_COUNT,
            slots: LEGACY_MOVE_SLOTS,
            values: 1,
            has_margin: true,
        };
        match version {
            FORMAT_VERSION => Some(Self::CURRENT),
            FORMAT_WITH_MARGIN => Some(legacy),
            FORMAT_WITHOUT_MARGIN => Some(Self {
                has_margin: false,
                ..legacy
            }),
            _ => None,
        }
    }

    /// Dimensions a reader must agree on, in header order after the version.
    fn dimensions(self) -> [u32; 3] {
        [self.tokens, FEATURE_COUNT, self.slots].map(|dimension| dimension as u32)
    }

    fn floats(self) -> usize {
        self.tokens * FEATURE_COUNT + self.slots + self.values + usize::from(self.has_margin)
    }
}

/// Writes `samples` as one shard.
///
/// # Errors
///
/// Returns the writer's I/O error.
pub fn write_samples(mut writer: impl Write, samples: &[Sample]) -> io::Result<()> {
    writer.write_all(&MAGIC)?;
    writer.write_all(&FORMAT_VERSION.to_le_bytes())?;
    for dimension in Layout::CURRENT.dimensions() {
        writer.write_all(&dimension.to_le_bytes())?;
    }
    writer.write_all(&(samples.len() as u64).to_le_bytes())?;
    let mut record = Vec::with_capacity(Layout::CURRENT.floats() * FLOAT_BYTES);
    for sample in samples {
        record.clear();
        let floats = sample.position.tokens.as_flattened().iter();
        let margin = [sample.margin.unwrap_or(f32::NAN)];
        for value in floats
            .chain(&sample.policy)
            .chain(&sample.value)
            .chain(&margin)
        {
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
    let layout = Layout::of_format(read_u32(&mut reader)?).ok_or(ShardError::Incompatible)?;
    for expected in layout.dimensions() {
        if read_u32(&mut reader)? != expected {
            return Err(ShardError::Incompatible);
        }
    }
    let count = usize::try_from(read_u64(&mut reader)?).map_err(|_| ShardError::Incompatible)?;
    let mut samples = Vec::with_capacity(count.min(PREALLOCATION_LIMIT));
    let mut record = vec![0; layout.floats() * FLOAT_BYTES];
    let mut floats = vec![0.0; layout.floats()];
    for _ in 0..count {
        reader.read_exact(&mut record)?;
        for (float, bytes) in floats.iter_mut().zip(record.chunks_exact(FLOAT_BYTES)) {
            *float = f32::from_le_bytes(bytes.try_into().expect("chunks have four bytes"));
        }
        samples.push(parse_record(layout, &floats));
    }
    Ok(samples)
}

fn parse_record(layout: Layout, floats: &[f32]) -> Sample {
    let (tokens, rest) = floats.split_at(layout.tokens * FEATURE_COUNT);
    let (policy, rest) = rest.split_at(layout.slots);
    let (value, rest) = rest.split_at(layout.values);
    let margin = rest.first().copied().filter(|margin| !margin.is_nan());
    let rows: Vec<[f32; FEATURE_COUNT]> = tokens
        .chunks_exact(FEATURE_COUNT)
        .map(|row| row.try_into().expect("rows have every feature"))
        .collect();
    if layout == Layout::CURRENT {
        let mut position = Position {
            tokens: [[0.0; FEATURE_COUNT]; TOKEN_COUNT],
        };
        position.tokens.copy_from_slice(&rows);
        return Sample {
            position,
            policy: policy.try_into().expect("policy has every slot"),
            value: value.try_into().expect("value has every seat"),
            margin,
        };
    }
    Sample {
        position: legacy::position(&rows),
        policy: legacy::policy(policy),
        value: legacy::value(value[0]),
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
            value: [seed / 10.0, 0.5, 0.0, 0.5 - seed / 10.0],
            margin: Some(-seed / 20.0),
        }
    }

    fn shard(samples: &[Sample]) -> Vec<u8> {
        let mut bytes = Vec::new();
        write_samples(&mut bytes, samples).expect("writing to memory succeeds");
        bytes
    }

    /// A two-player shard of the legacy `version`, one record per value.
    fn legacy_shard(version: u32, values: &[f32]) -> Vec<u8> {
        let layout = Layout::of_format(version).expect("legacy format");
        let mut bytes = MAGIC.to_vec();
        bytes.extend(version.to_le_bytes());
        for dimension in layout.dimensions() {
            bytes.extend(dimension.to_le_bytes());
        }
        bytes.extend((values.len() as u64).to_le_bytes());
        for &value in values {
            let mut floats = vec![0.0; layout.floats()];
            floats[LEGACY_TOKEN_COUNT * FEATURE_COUNT + LEGACY_MOVE_SLOTS] = value;
            if layout.has_margin {
                *floats.last_mut().expect("records hold floats") = 0.25;
            }
            bytes.extend(floats.iter().flat_map(|float| float.to_le_bytes()));
        }
        bytes
    }

    #[test]
    fn samples_round_trip() {
        let samples = vec![sample(1.0), sample(2.0)];

        assert_eq!(
            read_samples(shard(&samples).as_slice()).expect("shard is valid"),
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
    fn format_two_shards_become_two_player_samples() {
        let read = read_samples(legacy_shard(FORMAT_WITH_MARGIN, &[0.75]).as_slice())
            .expect("format 2 is still read");

        assert_eq!(read[0].value, [0.75, 0.25, 0.0, 0.0]);
        assert_eq!(read[0].margin, Some(0.25));
        assert_eq!(read[0].position.player_count(), 2);
    }

    #[test]
    fn format_one_shards_have_no_margin() {
        let read = read_samples(legacy_shard(FORMAT_WITHOUT_MARGIN, &[1.0, 0.0]).as_slice())
            .expect("format 1 is still read");

        assert_eq!(read.len(), 2);
        assert!(read.iter().all(|sample| sample.margin.is_none()));
        assert_eq!(read[1].value[1], 1.0);
    }

    #[test]
    fn foreign_file_is_incompatible() {
        let result = read_samples(b"PNG\x00\x00\x00\x00\x00".as_slice());

        assert!(matches!(result, Err(ShardError::Incompatible)));
    }

    #[test]
    fn truncated_shard_is_an_io_error() {
        let mut bytes = shard(&[sample(1.0)]);
        bytes.truncate(bytes.len() - 1);

        assert!(matches!(
            read_samples(bytes.as_slice()),
            Err(ShardError::Io(_))
        ));
    }
}
