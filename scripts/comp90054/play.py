"""Pits our agent against a COMP90054 player, the COMP90054 engine refereeing.

    python3 play.py <engine-dir> <player-file> <agent> [--games N] [--seed S]

`<engine-dir>` is a clone of a COMP90054 Azul repository, `<player-file>`
one of its players (relative to it), `<agent>` an `azul-agent` spec such as
`puct:200:model.bpk`. Seats alternate from one game to the next.
"""

import argparse
import importlib.util
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AGENT = os.path.join(HERE, "..", "..", "target", "release", "azul-agent")


def load_opponent(engine, player_file):
    path = os.path.join(engine, player_file)
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location("opponent", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.myPlayer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine")
    parser.add_argument("player_file")
    parser.add_argument("agent")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    arguments = parser.parse_args()

    engine = os.path.abspath(arguments.engine)
    # Our stand-in for func_timeout comes first, then the engine's modules.
    sys.path[:0] = [HERE, engine]
    os.chdir(engine)
    # The engine was written for Python before 3.12, whose randint still
    # took float bounds such as 1e10.
    randint = random.randint
    random.randint = lambda low, high: randint(int(low), int(high))
    from advance_model import AdvanceGameRunner
    from bridge_player import BridgePlayer

    opponent = load_opponent(engine, arguments.player_file)
    wins = losses = draws = 0
    margin = 0
    started = time.time()
    for game in range(arguments.games):
        seat = game % 2
        ours = BridgePlayer(seat, [AGENT, arguments.agent, str(arguments.seed + game)])
        players = [None, None]
        players[seat] = ours
        players[1 - seat] = opponent(1 - seat)
        runner = AdvanceGameRunner(
            players, seed=arguments.seed + game, time_limit=None, startRound_time_limit=None
        )
        traces = runner.Run()
        ours.close()
        difference = traces[seat][0] - traces[1 - seat][0]
        margin += difference
        if difference > 0:
            wins += 1
        elif difference < 0:
            losses += 1
        else:
            draws += 1
        print(
            f"game {game + 1}: {traces[seat][0]}-{traces[1 - seat][0]}  "
            f"total {wins}-{losses}-{draws}",
            flush=True,
        )
    played = arguments.games
    print(
        f"{wins} wins, {losses} losses, {draws} draws, "
        f"score {(wins + draws / 2) / played:.1%}, margin {margin / played:+.1f}, "
        f"{time.time() - started:.0f} s"
    )


if __name__ == "__main__":
    main()
