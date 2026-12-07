"""Positions sampled from the Lichess game database, one JSON record per position: the moves
that led to it, the move played, and the players' ratings."""

from __future__ import annotations

import io
import json
import random
import subprocess
from pathlib import Path

import chess
import chess.pgn

LICHESS = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"


def sample_positions(out, n: int, *, month: str = "2019-07", event: str = "Rated Blitz", per_game: int = 3,
                     min_ply: int = 8, seed: int = 0) -> int:
    """Write `n` positions from one month of rated Lichess games to `out`, one JSON line each.

    Streams the head of the month's .pgn.zst (curl | zstd -dc), keeps games whose Event tag
    contains `event` and that have both ratings, and takes up to `per_game` positions per game
    at plies >= `min_ply`, so the 8-ply history is real. A record holds the UCI moves before
    the position, the move played, the ratings, the time control and the result. Returns the
    number of positions written."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    curl = subprocess.Popen(["curl", "-s", LICHESS.format(month=month)], stdout=subprocess.PIPE)
    zstd = subprocess.Popen(["zstd", "-dc"], stdin=curl.stdout, stdout=subprocess.PIPE)
    stream = io.TextIOWrapper(zstd.stdout, encoding="utf-8", errors="replace")
    n_pos = 0
    with out.open("w") as f:
        while n_pos < n:
            game = chess.pgn.read_game(stream)
            if game is None:
                break
            h = game.headers
            if event not in h.get("Event", "") or not h.get("WhiteElo", "").isdigit() \
                    or not h.get("BlackElo", "").isdigit():
                continue
            moves = []
            node = game
            while node.variations:
                node = node.variation(0)
                moves.append(node.move.uci())
            if len(moves) <= min_ply:
                continue
            plies = rng.sample(range(min_ply, len(moves)), min(per_game, len(moves) - min_ply))
            for ply in sorted(plies):
                if n_pos >= n:
                    break
                rec = {"game": h.get("Site", "").rsplit("/", 1)[-1], "ply": ply,
                       "moves": " ".join(moves[:ply]), "played": moves[ply],
                       "white_elo": int(h["WhiteElo"]), "black_elo": int(h["BlackElo"]),
                       "tc": h.get("TimeControl", ""), "result": h.get("Result", "")}
                f.write(json.dumps(rec) + "\n")
                n_pos += 1
    for p in (zstd, curl):
        p.kill()
    return n_pos


def load_positions(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def board_of(rec) -> chess.Board:
    """The position of a record, with its move stack (so the history is real)."""
    b = chess.Board()
    for m in rec["moves"].split():
        b.push_uci(m)
    return b


def ratings_of(rec):
    """(self_elo, oppo_elo): the mover's rating first."""
    white_to_move = rec["ply"] % 2 == 0
    w, bl = rec["white_elo"], rec["black_elo"]
    return (w, bl) if white_to_move else (bl, w)
