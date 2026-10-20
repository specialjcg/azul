//! `azul-records <records-dir> <output-dir>`
//!
//! Replays every Faïence record under `<records-dir>` (`.jsonl` files, any
//! depth) and writes the moves as samples: `human.bin` for the human seat,
//! `network.bin` for the network opponent. Records that do not replay are
//! counted by reason and skipped.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use azul_encoding::{Sample, write_samples};
use azul_records::{FaienceGame, ReplayError, parse_line, replay};

/// Samples of one seat kind.
#[derive(Default)]
struct Collected {
    human: Vec<Sample>,
    network: Vec<Sample>,
    replayed: usize,
    rejected: BTreeMap<String, usize>,
}

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [records, output] = arguments.as_slice() else {
        bail!("usage: azul-records <records-dir> <output-dir>");
    };
    let mut files = Vec::new();
    find_records(Path::new(records), &mut files)?;
    files.sort();
    let mut collected = Collected::default();
    for file in &files {
        collect_file(file, &mut collected)?;
    }
    fs::create_dir_all(output).context("cannot create output directory")?;
    save(&Path::new(output).join("human.bin"), &collected.human)?;
    save(&Path::new(output).join("network.bin"), &collected.network)?;
    eprintln!(
        "{} games replayed: {} human and {} network samples",
        collected.replayed,
        collected.human.len(),
        collected.network.len()
    );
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
    let replayed = match replay(record) {
        Ok(replayed) => replayed,
        Err(error) => {
            *collected.rejected.entry(reason(&error)).or_default() += 1;
            return;
        }
    };
    collected.replayed += 1;
    for (recorded, sample) in record.moves.iter().zip(replayed.samples()) {
        if recorded.player == record.human_seat {
            collected.human.push(sample);
        } else {
            collected.network.push(sample);
        }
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
