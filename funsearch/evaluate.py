"""Evaluates a candidate `bonus` on the compute machine.

The candidate is checked by `guard`, written over
`crates/azul-prior-bonus/src/candidate.rs` in a copy of the workspace on the
compute machine (never the copy the training loop runs from), compiled, then
played as `puctb` against the plain `puct` network: once on the train deals,
once on held-out deals the LLM never hears about. The engine plays every
move; the candidate only shifts priors, and `azul-prior-bonus` replaces any
answer of the wrong length or not finite by zeros, counting it.
"""

import dataclasses
import re
import shlex
import subprocess
import time
from pathlib import Path

from guard import check

REPO = Path(__file__).resolve().parent.parent


@dataclasses.dataclass
class Settings:
    host: str = "gpu-ollama"
    remote_dir: str = "azul-funsearch"
    model: str = "$HOME/azul-data/model-gen38.bpk"
    cores: str = "32-47"
    jobs: int = 16
    gpu: str = "0"
    # False: CPU backend, for tests while the GPUs train.
    cuda: bool = True
    iterations: int = 64
    train_games: int = 400
    held_games: int = 200
    # A multiple of 2, 3 and 4, far from the train deals.
    held_first_game: int = 1_200_000
    concurrency: int = 200
    build_timeout: int = 900
    arena_timeout: int = 1800
    # Score points lost per percent of calls repaired.
    repair_penalty: float = 0.5


@dataclasses.dataclass
class Result:
    status: str  # ok | rejected | build_error | crashed | timeout
    fitness: float | None = None
    train: float | None = None
    train_margin: float | None = None
    held: float | None = None
    held_margin: float | None = None
    repair_rate: float | None = None
    error: str | None = None
    seconds: float = 0.0


def ssh(settings: Settings, command: str, stdin: str | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-o", "ConnectTimeout=60", settings.host, command],
        input=stdin, capture_output=True, text=True, timeout=timeout,
    )


def sync(settings: Settings) -> None:
    """Copies the workspace sources to the compute machine and builds once."""
    sources = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "crates"]
    subprocess.run(
        ["rsync", "-a", "--delete", "--exclude", "target", *sources, f"{settings.host}:{settings.remote_dir}/"],
        cwd=REPO, check=True,
    )
    built = build(settings, timeout=3600)
    if built.returncode != 0:
        raise RuntimeError("initial build failed:\n" + built.stdout[-3000:] + built.stderr[-3000:])


def build(settings: Settings, timeout: int) -> subprocess.CompletedProcess:
    command = (
        f"export PATH=$HOME/.cargo/bin:$PATH && cd {settings.remote_dir} && "
        f"taskset -c {settings.cores} timeout {timeout} "
        f"cargo build --profile funsearch -p azul-arena {'--features cuda' if settings.cuda else ''} --bin azul-arena "
        f"-j {settings.jobs} --message-format short -q"
    )
    return ssh(settings, command, timeout=timeout + 60)


def arena(settings: Settings, games: int, first_game: int) -> subprocess.CompletedProcess:
    model = settings.model
    command = (
        f"cd {settings.remote_dir} && CUDA_VISIBLE_DEVICES={settings.gpu} "
        f"taskset -c {settings.cores} timeout {settings.arena_timeout} "
        f"target/funsearch/azul-arena {games} puctb:{settings.iterations}:{model} "
        f"puct:{settings.iterations}:{model} {'--half' if settings.cuda else ''} --concurrent {settings.concurrency} "
        f"--first-game {first_game}"
    )
    return ssh(settings, command, timeout=settings.arena_timeout + 60)


SCORE = re.compile(r"score ([0-9.]+) % ± ([0-9.]+)")
BONUS = re.compile(r"prior bonus: (\d+) calls, (\d+) repaired")


def parse_arena(output: str) -> tuple[float, float, float]:
    """Score and margin in percent, share of bonus calls repaired."""
    score = SCORE.search(output)
    bonus = BONUS.search(output)
    if not score or not bonus:
        raise ValueError("arena output without a score:\n" + output[-1500:])
    calls, repaired = int(bonus.group(1)), int(bonus.group(2))
    return float(score.group(1)), float(score.group(2)), repaired / max(calls, 1)


def compiler_errors(output: str, limit: int = 2500) -> str:
    lines = [line for line in output.splitlines() if "error" in line or "warning: unused" in line]
    text = "\n".join(lines) or output
    return text[-limit:]


def evaluate(code: str, settings: Settings, held: bool = True) -> Result:
    started = time.monotonic()
    reason = check(code)
    if reason:
        return Result("rejected", error=reason)
    target = f"{settings.remote_dir}/crates/azul-prior-bonus/src/candidate.rs"
    written = ssh(settings, f"cat > {shlex.quote(target)}", stdin=code, timeout=120)
    if written.returncode != 0:
        raise RuntimeError("cannot write candidate: " + written.stderr)
    try:
        built = build(settings, settings.build_timeout)
    except subprocess.TimeoutExpired:
        return Result("timeout", error="compilation took too long", seconds=time.monotonic() - started)
    if built.returncode != 0:
        status = "timeout" if built.returncode == 124 else "build_error"
        return Result(status, error=compiler_errors(built.stdout + built.stderr), seconds=time.monotonic() - started)

    runs = [(settings.train_games, 0)]
    if held:
        runs.append((settings.held_games, settings.held_first_game))
    scores = []
    for games, first_game in runs:
        try:
            played = arena(settings, games, first_game)
        except subprocess.TimeoutExpired:
            return Result("timeout", error="arena took too long", seconds=time.monotonic() - started)
        if played.returncode != 0:
            status = "timeout" if played.returncode == 124 else "crashed"
            return Result(status, error=(played.stderr or played.stdout)[-2000:], seconds=time.monotonic() - started)
        scores.append(parse_arena(played.stdout))

    train, train_margin, repair_rate = scores[0]
    held_score, held_margin = (scores[1][0], scores[1][1]) if held else (None, None)
    fitness = train - settings.repair_penalty * 100 * repair_rate
    return Result(
        "ok", fitness=fitness, train=train, train_margin=train_margin, held=held_score,
        held_margin=held_margin, repair_rate=repair_rate, seconds=time.monotonic() - started,
    )
