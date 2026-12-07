#!/usr/bin/env python
"""Maia-3's top moves at a ladder of ratings, and Stockfish's verdict on each.

    python scripts/fixture.py --position royal_fork
    python scripts/fixture.py --fen "<fen>" [--moves e2e4 e7e5 ...] [--elos 1000 1500 2000]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a clone without installing

import chess
import chess.engine

from maia3_interp import POSITIONS, Position, load_engine


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--position", choices=sorted(POSITIONS), help="a named test position from maia3_interp.positions")
    g.add_argument("--fen")
    ap.add_argument("--moves", nargs="*", default=(), help="UCI moves played after --fen")
    ap.add_argument("--elos", nargs="+", type=int, default=(1000, 1500, 2000))
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--stockfish", default=shutil.which("stockfish"), help="path to the Stockfish binary")
    ap.add_argument("--depth", type=int, default=18)
    args = ap.parse_args()

    pos = POSITIONS[args.position] if args.position else Position("cli", args.fen, tuple(args.moves))
    board = pos.board()
    print(f"{pos.name}: {board.fen()}  ({len(board.move_stack)} plies of history)")
    print(board)

    eng = load_engine(args.model)
    seen: dict[str, chess.Move] = {}
    rows = {}
    for elo in args.elos:
        out = eng.evaluate(board, elo)
        rows[elo] = dict(out["policy"])
        for uci, _ in out["policy"][: args.top]:
            seen.setdefault(uci, chess.Move.from_uci(uci))
    if pos.played:
        seen.setdefault(pos.played, chess.Move.from_uci(pos.played))

    sf = {}
    if args.stockfish:
        with chess.engine.SimpleEngine.popen_uci(args.stockfish) as sfe:
            for uci, mv in seen.items():
                info = sfe.analyse(board, chess.engine.Limit(depth=args.depth), root_moves=[mv])
                sf[uci] = info["score"].pov(board.turn)
    else:
        print("(no Stockfish found; pass --stockfish)")

    moves = sorted(seen, key=lambda u: -max(rows[e].get(u, 0.0) for e in args.elos))
    head = f"{'move':8s}" + "".join(f"{'Maia ' + str(e):>11s}" for e in args.elos) + f"{'Stockfish':>12s}"
    print(head)
    for uci in moves:
        san = board.san(seen[uci]) + ("  <- played" if uci == pos.played else "")
        line = f"{board.san(seen[uci]):8s}" + "".join(f"{rows[e].get(uci, 0.0):>10.1%} " for e in args.elos)
        line += f"{str(sf.get(uci, '')):>12s}" + ("   <- played" if uci == pos.played else "")
        print(line)


if __name__ == "__main__":
    main()
