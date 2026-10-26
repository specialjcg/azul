"""A COMP90054 player that asks our `azul-agent` for every move.

The COMP90054 engine stays the referee: each turn its state is translated
into our engine's JSON, and the move we get back is found among the moves
it offers.
"""

import json
import subprocess

from utils import Move, Tile

COLORS = ["Blue", "Yellow", "Red", "Black", "White"]
SIDE = 5


def counts(tiles):
    """Our tile counts, by color index, from a list or a dict of tiles."""
    if isinstance(tiles, dict):
        return [int(tiles[tile]) for tile in Tile]
    result = [0] * len(COLORS)
    for tile in tiles:
        result[int(tile)] += 1
    return result


def board(player, has_token):
    lines = []
    for row in range(SIDE):
        number = player.lines_number[row]
        if number == 0:
            lines.append("Empty")
        else:
            color = COLORS[int(player.lines_tile[row])]
            lines.append({"Filling": {"color": color, "count": number}})
    wall = 0
    for row in range(SIDE):
        for column in range(SIDE):
            if player.grid_state[row][column] == 1:
                wall |= 1 << (row * SIDE + column)
    return {
        "pattern_lines": lines,
        "wall": wall,
        "floor": {"tiles": counts(player.floor_tiles), "has_first_player_token": has_token},
        "score": max(0, int(player.score)),
    }


# Our engine keeps room for four seats and nine factories; fewer are in play.
SEATS = 4
FACTORIES = 9
EMPTY_BOARD = {
    "pattern_lines": ["Empty"] * SIDE,
    "wall": 0,
    "floor": {"tiles": [0] * len(COLORS), "has_first_player_token": False},
    "score": 0,
}


def to_game(state, current):
    """`state` from the COMP90054 engine, `current` to move, as our JSON."""
    holder = state.next_first_player if state.first_player_taken else None
    next_first = state.next_first_player if holder is not None else state.first_player
    factories = [counts(factory.tiles) for factory in state.factories]
    boards = [board(player, holder == index) for index, player in enumerate(state.players)]
    return {
        "boards": boards + [EMPTY_BOARD] * (SEATS - len(boards)),
        "player_count": len(boards),
        "table": {
            "factories": factories + [[0] * len(COLORS)] * (FACTORIES - len(factories)),
            "factory_count": len(factories),
            "center": counts(state.centre_pool.tiles),
            "has_first_player_token": not state.first_player_taken,
        },
        "supply": {"bag": counts(state.bag), "lid": counts(state.bag_used)},
        "current_player": current,
        "next_round_first_player": next_first,
        "round": len(state.players[0].player_trace.round_scores),
        "outcome": None,
    }


def matches(ours, theirs):
    kind, factory, grab = theirs
    source = ours["source"]
    if source == "Center":
        if kind != Move.TAKE_FROM_CENTRE:
            return False
    elif kind != Move.TAKE_FROM_FACTORY or factory != source["Factory"]:
        return False
    if COLORS[int(grab.tile_type)] != ours["color"]:
        return False
    destination = ours["destination"]
    line = -1 if destination == "Floor" else destination["PatternLine"]
    return grab.pattern_line_dest == line and (line == -1 or grab.num_to_pattern_line > 0)


class BridgePlayer:
    """Plays for seat `_id` through an `azul-agent` process."""

    def __init__(self, _id, command):
        self.id = _id
        self.agent = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def StartRound(self, game_state):
        return None

    def SelectMove(self, moves, game_state):
        self.agent.stdin.write(json.dumps(to_game(game_state, self.id)) + "\n")
        self.agent.stdin.flush()
        ours = json.loads(self.agent.stdout.readline())
        for move in moves:
            if matches(ours, move):
                return move
        raise RuntimeError(f"no COMP90054 move matches {ours}")

    def close(self):
        self.agent.stdin.close()
        self.agent.wait()
