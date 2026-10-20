//! `azul-records <records-dir> <output-dir> [network|all]`
//!
//! Replays every Faïence record under `<records-dir>` (`.jsonl` files, any
//! depth) and writes every position as a sample, in shards of whole games.
//! Policy targets come from the network's moves only (default; human moves
//! then teach the value only) or from every move (`all`). Records that do not
//! replay are counted by reason and skipped.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use azul_encoding::{Sample, write_samples};
use azul_engine::PlayerId;
use azul_records::{FaienceGame, ReplayError, parse_line, replay};

const GAMES_PER_SHARD: usize = 100;

/// Whose moves are policy targets.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PolicySource {
    Network,
    Everyone,
}

/// Replayed games, as samples, and the reasons of rejected records.
struct Collected {
    policy_source: PolicySource,
    games: Vec<Vec<Sample>>,
    rejected: BTreeMap<String, usize>,
}

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let (records, output, policy_source) = match arguments.as_slice() {
        [records, output] => (records, output, PolicySource::Network),
        [records, output, source] if source == "network" => {
            (records, output, PolicySource::Network)
        }
        [records, output, source] if source == "all" => (records, output, PolicySource::Everyone),
        _ => bail!("usage: azul-records <records-dir> <output-dir> [network|all]"),
    };
    let mut files = Vec::new();
    find_records(Path::new(records), &mut files)?;
    files.sort();
    let mut collected = Collected {
        policy_source,
        games: Vec::new(),
        rejected: BTreeMap::new(),
    };
    for file in &files {
        collect_file(file, &mut collected)?;
    }
    fs::create_dir_all(output).context("cannot create output directory")?;
    for (index, games) in collected.games.chunks(GAMES_PER_SHARD).enumerate() {
        let samples: Vec<Sample> = games.iter().flatten().cloned().collect();
        save(
            &Path::new(output).join(format!("faience-{index:04}.bin")),
            &samples,
        )?;
    }
    eprintln!("{} games replayed", collected.games.len());
    for (reason, count) in &collected.rejected {
        eprintln!("rejected {count}: {reason}");
    }
    Ok(())
}

/// Every `.jsonl` file under `directory`.
fn find_records(directory: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    let entries =
        fs::read_dir(directory).with_context(|| format!("cannot list {}", directory.display()))?;
    for entry in entries {
        let path = entry.context("cannot read directory entry")?.path();
        if path.is_dir() {
            find_records(&path, files)?;
        } else if path
            .extension()
            .is_some_and(|extension| extension == "jsonl")
        {
            files.push(path);
        }
    }
    Ok(())
}

fn collect_file(file: &Path, collected: &mut Collected) -> Result<()> {
    let text =
        fs::read_to_string(file).with_context(|| format!("cannot read {}", file.display()))?;
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        match parse_line(line) {
            Ok(record) => collect_record(&record, collected),
            Err(error) => *collected.rejected.entry(error.to_string()).or_default() += 1,
        }
    }
    Ok(())
}

fn collect_record(record: &FaienceGame, collected: &mut Collected) {
    match replay(record) {
        Ok(replayed) => {
            let human = if record.human_seat == 0 {
                PlayerId::First
            } else {
                PlayerId::Second
            };
            let policy_source = collected.policy_source;
            collected.games.push(
                replayed.samples(|mover| policy_source == PolicySource::Everyone || mover != human),
            );
        }
        Err(error) => *collected.rejected.entry(reason(&error)).or_default() += 1,
    }
}

/// The kind of failure, without the details that differ per game.
fn reason(error: &ReplayError) -> String {
    let text = format!("{error:?}");
    text.split([' ', '{', '('])
        .next()
        .unwrap_or_default()
        .to_owned()
}

fn save(path: &Path, samples: &[Sample]) -> Result<()> {
    let file = File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    write_samples(&mut writer, samples).context("cannot write samples")?;
    writer.flush().context("cannot flush samples")
}
