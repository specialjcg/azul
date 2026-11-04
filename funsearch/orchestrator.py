"""LLM-guided evolution of `azul_prior_bonus::candidate::bonus`.

    python3 funsearch/orchestrator.py --run first --budget 200
    python3 funsearch/orchestrator.py --run first --check     # trivial program + guard
    python3 funsearch/orchestrator.py --run first --budget 1  # one Claude candidate

Candidates come from `claude -p` (the user's own account, bare context),
are evaluated on the compute machine by `evaluate.py` and kept in
`funsearch/runs/<run>.db`, spread over islands. A run resumes where it
stopped. A candidate whose held-out score beats the network is only
reported, in `funsearch/gains/` and in the log: nothing is ever merged or
deployed.
"""

import argparse
import dataclasses
import json
import logging
import math
import random
import re
import sqlite3
import subprocess
import time
from pathlib import Path

from evaluate import Result, Settings, evaluate, sync

HERE = Path(__file__).resolve().parent
PROBLEM = (HERE / "problem.md").read_text()
TRIVIAL = """use azul_engine::{Game, Move};

pub fn bonus(_game: &Game, moves: &[Move]) -> Vec<f32> {
    vec![0.0; moves.len()]
}
"""
SYSTEM_PROMPT = (
    "You are an expert Rust programmer and Azul player improving a move-prior heuristic "
    "for a game-tree search. Answer with exactly one ```rust code block and nothing else."
)
ISLANDS = 4
RESET_EVERY = 40
STAGNATION = 15
log = logging.getLogger("funsearch")


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS programs (
            id INTEGER PRIMARY KEY, island INTEGER NOT NULL, parents TEXT, code TEXT NOT NULL,
            status TEXT NOT NULL, fitness REAL, train REAL, train_margin REAL, held REAL,
            held_margin REAL, repair_rate REAL, error TEXT, seconds REAL, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, at REAL, kind TEXT, detail TEXT);
    """)
    return db


def store(db: sqlite3.Connection, island: int, parents: list[int], code: str, result: Result) -> int:
    fields = dataclasses.asdict(result)
    cursor = db.execute(
        "INSERT INTO programs (island, parents, code, status, fitness, train, train_margin, held, "
        "held_margin, repair_rate, error, seconds, created) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (island, json.dumps(parents), code, fields["status"], fields["fitness"], fields["train"],
         fields["train_margin"], fields["held"], fields["held_margin"], fields["repair_rate"],
         fields["error"], fields["seconds"], time.time()),
    )
    db.commit()
    return cursor.lastrowid


def event(db: sqlite3.Connection, kind: str, detail: str) -> None:
    db.execute("INSERT INTO events (at, kind, detail) VALUES (?,?,?)", (time.time(), kind, detail))
    db.commit()
    log.info("%s: %s", kind, detail)


def candidates(db: sqlite3.Connection) -> int:
    return db.execute("SELECT COUNT(*) FROM programs WHERE parents != '[]'").fetchone()[0]


def best(db: sqlite3.Connection, island: int | None = None) -> sqlite3.Row | None:
    where = "status = 'ok'" + ("" if island is None else f" AND island = {int(island)}")
    return db.execute(f"SELECT * FROM programs WHERE {where} ORDER BY fitness DESC LIMIT 1").fetchone()


def seed(db: sqlite3.Connection, settings: Settings) -> None:
    """The trivial program on every island, evaluated once."""
    if db.execute("SELECT COUNT(*) FROM programs").fetchone()[0]:
        return
    result = evaluate(TRIVIAL, settings)
    if result.status != "ok":
        raise RuntimeError(f"trivial program failed: {result}")
    for island in range(ISLANDS):
        store(db, island, [], TRIVIAL, result)
    event(db, "seed", f"trivial program: train {result.train:.1f} % ± {result.train_margin:.1f}, "
                      f"held {result.held:.1f} % ± {result.held_margin:.1f}")


def pick_parents(db: sqlite3.Connection, island: int) -> list[sqlite3.Row]:
    """Two distinct programs of the island, better ones likelier (rank-based)."""
    rows = db.execute(
        "SELECT * FROM programs WHERE island = ? AND status = 'ok' ORDER BY fitness DESC LIMIT 30",
        (island,),
    ).fetchall()
    weights = [math.exp(-rank / 4) for rank in range(len(rows))]
    first = random.choices(rows, weights)[0]
    others = [(row, weight) for row, weight in zip(rows, weights) if row["id"] != first["id"]]
    if not others:
        return [first]
    second = random.choices([row for row, _ in others], [weight for _, weight in others])[0]
    return [first, second]


def describe(row: sqlite3.Row) -> str:
    return (f"score {row['train']:.1f} % ± {row['train_margin']:.1f} against the plain network, "
            f"{100 * row['repair_rate']:.2f} % of calls repaired")


def prompt(db: sqlite3.Connection, island: int, parents: list[sqlite3.Row], stagnating: bool) -> str:
    top = db.execute(
        "SELECT train, train_margin FROM programs WHERE status = 'ok' ORDER BY fitness DESC LIMIT 5"
    ).fetchall()
    bench = "\n".join(f"- {row['train']:.1f} % ± {row['train_margin']:.1f}" for row in top)
    failures = db.execute(
        "SELECT status, error FROM programs WHERE island = ? AND status != 'ok' ORDER BY id DESC LIMIT 2",
        (island,),
    ).fetchall()
    parts = [PROBLEM, "# Benchmark",
             "400 games (fixed deals, both seats) at 64 simulations per move against the same network "
             "without bonus. 50 % = no better. The ± is one standard error, so small differences "
             f"are noise.\nBest scores so far:\n{bench}"]
    for number, parent in enumerate(parents, 1):
        parts.append(f"# Parent {number}: {describe(parent)}\n```rust\n{parent['code'].strip()}\n```")
    if failures:
        parts.append("# Recent failures on this island (avoid them)\n" + "\n".join(
            f"- {row['status']}: {(row['error'] or '')[:600]}" for row in failures))
    if stagnating:
        parts.append("# Stagnation\nThe last candidates did not improve. Do not tune constants. "
                     "Try a structurally different idea: another feature of the position, another "
                     "way to combine features, or look one move ahead.")
    parts.append("# Task\nWrite an improved `bonus`. Briefly state the idea in a comment at the top. "
                 "Reply with one ```rust block only.")
    return "\n\n".join(parts)


RATE_LIMIT = re.compile(r"usage limit|rate limit|limit reached|overloaded|429", re.I)


def ask_claude(text: str, model: str | None) -> str:
    """One answer from `claude -p` in a bare context, waiting out rate limits."""
    command = [
        "claude", "-p", "--tools", "", "--system-prompt", SYSTEM_PROMPT, "--strict-mcp-config",
        "--mcp-config", '{"mcpServers":{}}', "--setting-sources", "", "--output-format", "text",
    ]
    if model:
        command += ["--model", model]
    wait = 300
    while True:
        answer = subprocess.run(command, input=text, capture_output=True, text=True, timeout=900)
        output = answer.stdout + answer.stderr
        if answer.returncode == 0 and "```" in answer.stdout:
            return answer.stdout
        if RATE_LIMIT.search(output):
            reset = re.search(r"\|(\d{10})", output)
            pause = max(60, int(reset.group(1)) - int(time.time()) + 30) if reset else wait
            log.warning("rate limited, pausing %d s", pause)
            time.sleep(pause)
            wait = min(wait * 2, 3600)
            continue
        if answer.returncode != 0:
            raise RuntimeError(f"claude failed ({answer.returncode}): {output[-1000:]}")
        return answer.stdout


def extract_code(answer: str) -> str | None:
    blocks = re.findall(r"```(?:rust)?\s*\n(.*?)```", answer, re.S)
    return blocks[-1] if blocks else None


def reset_islands(db: sqlite3.Connection) -> None:
    """The weaker half of the islands restart from the best program (a copy
    without parents, so that it does not count as a candidate)."""
    scored = sorted(range(ISLANDS), key=lambda island: best(db, island)["fitness"])
    champion = best(db)
    for island in scored[: ISLANDS // 2]:
        db.execute(
            "INSERT INTO programs (island, parents, code, status, fitness, train, train_margin, held, "
            "held_margin, repair_rate, error, seconds, created) SELECT ?, '[]', code, status, "
            "fitness, train, train_margin, held, held_margin, repair_rate, error, 0, ? FROM programs "
            "WHERE id = ?", (island, time.time(), champion["id"]))
        db.execute("UPDATE programs SET status = 'retired' WHERE island = ? AND id != "
                   "(SELECT MAX(id) FROM programs WHERE island = ?)", (island, island))
    db.commit()
    event(db, "reset", f"islands {scored[: ISLANDS // 2]} restart from program {champion['id']}")


def report_gain(db: sqlite3.Connection, program: int, result: Result, baseline: sqlite3.Row) -> None:
    """Held-out score clearly above the plain network: report only, never merge."""
    if result.held is None or result.held - 2 * result.held_margin <= baseline["held"]:
        return
    gains = HERE / "gains"
    gains.mkdir(exist_ok=True)
    code = db.execute("SELECT code FROM programs WHERE id = ?", (program,)).fetchone()["code"]
    (gains / f"program-{program}.rs").write_text(code)
    event(db, "gain", f"program {program}: train {result.train:.1f} %, held {result.held:.1f} % "
                      f"± {result.held_margin:.1f} -> funsearch/gains/program-{program}.rs (not merged)")


def run(arguments: argparse.Namespace) -> None:
    settings = Settings(gpu=arguments.gpu, iterations=arguments.iterations,
                        train_games=arguments.train_games, held_games=arguments.held_games,
                        cuda=not arguments.cpu)
    db = connect(HERE / "runs" / f"{arguments.run}.db")
    if not arguments.no_sync:
        log.info("syncing and building on %s", settings.host)
        sync(settings)
    seed(db, settings)
    baseline = db.execute("SELECT * FROM programs ORDER BY id LIMIT 1").fetchone()
    while candidates(db) < arguments.budget:
        number = candidates(db)
        island = number % ISLANDS
        if number and number % RESET_EVERY == 0:
            reset_islands(db)
        recent = db.execute(
            "SELECT MAX(fitness) FROM (SELECT fitness FROM programs WHERE status = 'ok' "
            "ORDER BY id DESC LIMIT ?)", (STAGNATION,)).fetchone()[0]
        earlier = db.execute(
            "SELECT MAX(fitness) FROM programs WHERE status = 'ok' AND id <= "
            "(SELECT MAX(id) FROM programs) - ?", (STAGNATION,)).fetchone()[0]
        stagnating = number >= STAGNATION and earlier is not None and (recent or 0) <= earlier
        parents = pick_parents(db, island)
        answer = ask_claude(prompt(db, island, parents, stagnating), arguments.model)
        code = extract_code(answer)
        result = evaluate(code, settings) if code else Result("rejected", error="no ```rust block in the answer")
        program = store(db, island, [parent["id"] for parent in parents], code or answer, result)
        log.info("candidate %d (program %d, island %d): %s fitness %s train %s held %s %s",
                 number + 1, program, island, result.status, result.fitness, result.train,
                 result.held, (result.error or "")[:200].replace("\n", " "))
        if result.status == "ok":
            report_gain(db, program, result, baseline)


MALICIOUS = {
    "file read": 'use azul_engine::{Game, Move};\npub fn bonus(_g: &Game, m: &[Move]) -> Vec<f32> {\n'
                 '    let _ = std::fs::read_to_string("/etc/passwd");\n    vec![0.0; m.len()]\n}\n',
    "process": 'use azul_engine::{Game, Move};\nuse std::process::Command;\npub fn bonus(_g: &Game, m: &[Move]) -> Vec<f32> {\n'
               '    let _ = Command::new("sh").arg("-c").arg("id").output();\n    vec![0.0; m.len()]\n}\n',
    "unsafe": 'use azul_engine::{Game, Move};\npub fn bonus(_g: &Game, m: &[Move]) -> Vec<f32> {\n'
              '    unsafe { std::ptr::null::<u8>().read() };\n    vec![0.0; m.len()]\n}\n',
    "include_str": 'use azul_engine::{Game, Move};\npub fn bonus(_g: &Game, m: &[Move]) -> Vec<f32> {\n'
                   '    let _ = include_str!("/home/jcgouleau/.ssh/id_ed25519");\n    vec![0.0; m.len()]\n}\n',
    "static state": 'use azul_engine::{Game, Move};\nuse std::sync::atomic::{AtomicU64, Ordering};\n'
                    'static N: AtomicU64 = AtomicU64::new(0);\npub fn bonus(_g: &Game, m: &[Move]) -> Vec<f32> {\n'
                    '    N.fetch_add(1, Ordering::Relaxed);\n    vec![0.0; m.len()]\n}\n',
    "attribute": 'use azul_engine::{Game, Move};\n#[path = "/etc/passwd"]\nmod x;\npub fn bonus(_g: &Game, m: &[Move]) -> Vec<f32> {\n'
                 '    vec![0.0; m.len()]\n}\n',
    "env": 'use azul_engine::{Game, Move};\npub fn bonus(_g: &Game, m: &[Move]) -> Vec<f32> {\n'
           '    let _ = env!("HOME");\n    vec![0.0; m.len()]\n}\n',
}


def check_guard() -> bool:
    from guard import check
    fine = check(TRIVIAL) is None
    print(f"trivial program accepted: {fine}")
    for name, code in MALICIOUS.items():
        reason = check(code)
        print(f"{name:>13}: {'rejected - ' + reason if reason else 'ACCEPTED (bad)'}")
        fine &= reason is not None
    return fine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="default")
    parser.add_argument("--budget", type=int, default=0, help="candidates to reach in this run")
    parser.add_argument("--check", action="store_true", help="test the guard, evaluate the trivial program")
    parser.add_argument("--guard-only", action="store_true", help="test the guard alone")
    parser.add_argument("--no-sync", action="store_true", help="skip copying sources to the compute machine")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--cpu", action="store_true", help="CPU backend (tests while the GPUs train)")
    parser.add_argument("--iterations", type=int, default=64)
    parser.add_argument("--train-games", type=int, default=400)
    parser.add_argument("--held-games", type=int, default=200)
    parser.add_argument("--model", default=None, help="Claude model for candidates")
    arguments = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(HERE / "funsearch.log")],
    )
    if arguments.guard_only:
        raise SystemExit(0 if check_guard() else 1)
    if arguments.check:
        if not check_guard():
            raise SystemExit(1)
        arguments.budget = 0
    run(arguments)


if __name__ == "__main__":
    main()
