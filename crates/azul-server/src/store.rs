//! Games kept on disk, one JSON file each, so that a restart of the server
//! does not forget them.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use azul_engine::Game;

/// Games left untouched this long are dropped when the server starts.
pub const MAX_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// A directory holding `<id>.json` for every game.
#[derive(Debug, Clone)]
pub struct GameStore {
    dir: PathBuf,
}

impl GameStore {
    /// The store in `dir`, created when missing.
    ///
    /// # Errors
    ///
    /// When the directory cannot be created.
    pub fn open(dir: impl Into<PathBuf>) -> io::Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    /// Writes `game` whole, through a temporary file so that a crash never
    /// leaves half of it.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub fn save(&self, id: u64, game: &Game) -> io::Result<()> {
        let json = serde_json::to_vec(game).map_err(io::Error::other)?;
        let temporary = self.dir.join(format!("{id}.json.tmp"));
        std::fs::write(&temporary, json)?;
        std::fs::rename(temporary, self.dir.join(format!("{id}.json")))
    }

    /// Every stored game, dropping those older than [`MAX_AGE`] and skipping
    /// the unreadable ones. Games are stored without their generator, so each
    /// draws from seed 0 until reseeded.
    #[must_use]
    pub fn load(&self) -> HashMap<u64, Game> {
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return HashMap::new();
        };
        entries
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let path = entry.path();
                let id = game_id(&path)?;
                if is_stale(&path) {
                    let _ = std::fs::remove_file(&path);
                    return None;
                }
                match read_game(&path) {
                    Ok(game) => Some((id, game)),
                    Err(error) => {
                        eprintln!("skipping {}: {error}", path.display());
                        None
                    }
                }
            })
            .collect()
    }
}

/// The identifier a `<id>.json` file stands for.
fn game_id(path: &Path) -> Option<u64> {
    if path.extension()? != "json" {
        return None;
    }
    path.file_stem()?.to_str()?.parse().ok()
}

fn is_stale(path: &Path) -> bool {
    std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|modified| modified.elapsed().ok())
        .is_some_and(|age| age > MAX_AGE)
}

fn read_game(path: &Path) -> io::Result<Game> {
    let bytes = std::fs::read(path)?;
    serde_json::from_slice(&bytes).map_err(io::Error::other)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;

    /// A fresh directory per test, under the system one.
    fn store(name: &str) -> GameStore {
        let dir = std::env::temp_dir().join(format!("azul-store-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        GameStore::open(dir).expect("temporary directory")
    }

    fn played_game() -> Game {
        let mut game = Game::new(5);
        let first = game.legal_moves()[0];
        game.play(first).expect("legal move");
        game
    }

    /// `game` as loading gives it back, its generator lost.
    fn stored(mut game: Game) -> Game {
        game.reseed(0);
        game
    }

    #[test]
    fn saved_games_come_back() {
        let store = store("saved");
        store.save(3, &played_game()).expect("writable");

        assert_eq!(store.load(), HashMap::from([(3, stored(played_game()))]));
    }

    #[test]
    fn saving_again_replaces_the_game() {
        let store = store("replace");
        store.save(1, &Game::new(5)).expect("writable");
        store.save(1, &played_game()).expect("writable");

        assert_eq!(store.load(), HashMap::from([(1, stored(played_game()))]));
    }

    #[test]
    fn stale_games_are_dropped() {
        let store = store("stale");
        store.save(1, &Game::new(5)).expect("writable");
        let old = SystemTime::now() - MAX_AGE - Duration::from_secs(60);
        std::fs::File::options()
            .write(true)
            .open(store.dir.join("1.json"))
            .and_then(|file| file.set_modified(old))
            .expect("settable time");

        assert!(store.load().is_empty());
        assert!(!store.dir.join("1.json").exists());
    }

    #[test]
    fn unreadable_files_are_skipped() {
        let store = store("unreadable");
        store.save(2, &Game::new(5)).expect("writable");
        std::fs::write(store.dir.join("1.json"), "not a game").expect("writable");
        std::fs::write(store.dir.join("notes.txt"), "{}").expect("writable");

        assert_eq!(store.load(), HashMap::from([(2, stored(Game::new(5)))]));
    }
}
