"""Forced lines: Lichess puzzles, an exact search for short mates, the move probe, and boards
with a line drawn on them (notebooks 11 and 12).

A puzzle is a position and its solution, a forced sequence m1, m2, m3, ...: the solver's
move, the forced or best reply, the solver's next move, and so on. For a mate-in-2 puzzle
m3 is checkmate."""

from __future__ import annotations

import csv
import io
import json
import math
import random
import subprocess
from pathlib import Path

import chess
import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import REPO

PUZZLES = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
LABELS = "maia3_interp/labels"                # search results kept in git: see mate_depths_many


# --- puzzles -----------------------------------------------------------------------------

def lichess_puzzles(n: int, theme: str = "mateIn2", n_moves: int = 3, path=None, megabytes: int = 40, seed: int = 0):
    """`n` puzzles with the given theme whose solution has exactly `n_moves` moves, as
    (boards, lines, records). `boards[i]` is the position the solver sees, with the
    opponent's last move on its move stack; `lines[i]` is the solution as chess.Move objects.

    Reads the first `megabytes` of the Lichess puzzle database (about 800,000 puzzles in 40 MB;
    needs curl and zstd) once and caches the sample at `path`. The database gives a position
    and one move of history, so the model sees a history of two boards, not eight."""
    path = Path(path) if path else REPO / "data" / "tutorial" / f"puzzles_{theme}_{n_moves}.jsonl"
    if not path.is_absolute():
        path = REPO / path
    have = sum(1 for _ in path.open()) if path.exists() else 0
    if have < n:
        curl = subprocess.Popen(["curl", "-sL", "-r", f"0-{megabytes * 1_000_000}", PUZZLES], stdout=subprocess.PIPE)
        text = subprocess.run(["zstd", "-dc"], stdin=curl.stdout, capture_output=True).stdout.decode("utf-8", "ignore")
        curl.wait()
        rows = []
        for r in csv.DictReader(io.StringIO(text)):
            if not r.get("Moves") or not r.get("Themes"):
                continue                                         # the cut-off last row
            if theme in r["Themes"].split() and len(r["Moves"].split()) == n_moves + 1:
                rows.append({"id": r["PuzzleId"], "fen": r["FEN"], "moves": r["Moves"],
                             "rating": int(r["Rating"]), "themes": r["Themes"]})
        if len(rows) < n:
            raise RuntimeError(f"only {len(rows)} '{theme}' puzzles in the first {megabytes} MB; raise `megabytes`")
        random.Random(seed).shuffle(rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for r in rows[:max(n, 2 * have)]:
                f.write(json.dumps(r) + "\n")
    recs = [json.loads(l) for l in path.open()][:n]
    boards, lines = zip(*(puzzle_line(r) for r in recs))
    return list(boards), list(lines), recs


def puzzle_line(rec):
    """(board, line) of a puzzle record: the database's position is one move before the
    puzzle starts, so its first move is played and stays on the board's move stack."""
    board = chess.Board(rec["fen"])
    moves = [chess.Move.from_uci(u) for u in rec["moves"].split()]
    board.push(moves[0])
    return board, moves[1:]


# --- exact search for short mates ----------------------------------------------------------

def can_mate(board: chess.Board, n: int) -> bool:
    """Can the side to move force checkmate in at most `n` of its own moves?"""
    return any(forces_mate(board, m, n) for m in list(board.legal_moves))


def forces_mate(board: chess.Board, move: chess.Move, n: int = 2) -> bool:
    """Does `move` force checkmate within `n` moves of the mover (this one included), whatever
    the opponent replies? Exhaustive, so only for small n: about 0.1 s per position for n = 2."""
    if n == 1 and not board.gives_check(move):
        return False
    board.push(move)
    try:
        if board.is_checkmate():
            return True
        if n == 1:
            return False
        replies = list(board.legal_moves)
        if not replies:
            return False                                        # stalemate
        for r in replies:
            board.push(r)
            ok = can_mate(board, n - 1)
            board.pop()
            if not ok:
                return False
        return True
    finally:
        board.pop()


def mating_moves(board: chess.Board, n: int = 2) -> set:
    """The legal moves that force mate within `n` moves."""
    return {m for m in list(board.legal_moves) if forces_mate(board, m, n)}


# The same search made fast enough for depth 3 on tens of thousands of positions. Two changes,
# neither of which costs exactness: the last move of a mate is looked for only among moves
# that can give check, and the reply that refuted the previous try is tried first.

def _checking_moves(board: chess.Board):
    """The legal moves that can give check (a few that do not are included). A direct check
    lands on a square from which the piece's kind attacks the king; a discovered check leaves
    a square on one of the king's lines; castling and en passant are always included."""
    king = board.king(not board.turn)
    occupied = board.occupied
    diag = chess.BB_DIAG_ATTACKS[king][chess.BB_DIAG_MASKS[king] & occupied]
    line = (chess.BB_RANK_ATTACKS[king][chess.BB_RANK_MASKS[king] & occupied]
            | chess.BB_FILE_ATTACKS[king][chess.BB_FILE_MASKS[king] & occupied])
    knight = chess.BB_KNIGHT_ATTACKS[king]
    pawn = chess.BB_PAWN_ATTACKS[not board.turn][king]
    by_kind = {chess.PAWN: pawn, chess.KNIGHT: knight, chess.BISHOP: diag, chess.ROOK: line,
               chess.QUEEN: diag | line, chess.KING: 0}
    uncover = (diag | line) & board.occupied_co[board.turn]
    for m in board.generate_legal_moves(~uncover, diag | line | knight):
        if m.promotion or chess.BB_SQUARES[m.to_square] & by_kind[board.piece_type_at(m.from_square)]:
            yield m
    yield from board.generate_legal_moves(uncover, chess.BB_ALL)
    yield from board.generate_castling_moves()
    yield from board.generate_legal_ep()


def _mates_now(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    mate = board.is_checkmate()
    board.pop()
    return mate


def _can_mate(board: chess.Board, n: int, killers: dict) -> bool:
    if n == 1:
        return any(_mates_now(board, m) for m in _checking_moves(board))
    return any(_forces(board, m, n, killers) for m in board.generate_legal_moves())


def _forces(board: chess.Board, move: chess.Move, n: int, killers: dict) -> bool:
    board.push(move)
    try:
        if board.is_checkmate():
            return True
        if n == 1:
            return False
        killer = killers.get(n)                                 # the reply that refuted the last try
        if killer is not None and board.is_legal(killer):
            board.push(killer)
            ok = _can_mate(board, n - 1, killers)
            board.pop()
            if not ok:
                return False
        else:
            killer = None
        replied = killer is not None
        for r in board.generate_legal_moves():
            replied = True
            if r == killer:
                continue
            board.push(r)
            ok = _can_mate(board, n - 1, killers)
            board.pop()
            if not ok:
                killers[n] = r
                return False
        return replied                                          # no reply at all is stalemate
    finally:
        board.pop()


def mate_depths(board: chess.Board, max_n: int = 3) -> dict:
    """{move: n} for every legal move that forces mate: n is the smallest number of the
    mover's moves (this one included) within which mate is forced, up to `max_n`. Moves that
    do not force mate within `max_n` are left out. Exact, and about five times faster than
    `forces_mate` at max_n = 3: roughly 70 ms per game position against 340."""
    board = board.copy(stack=False)
    killers, depths = {}, {}
    moves = list(board.legal_moves)
    for n in range(1, max_n + 1):
        for m in moves:
            if m not in depths and _forces(board, m, n, killers):
                depths[m] = n
    return depths


def _depths_of_fen(args):
    fen, max_n = args
    return {m.uci(): n for m, n in mate_depths(chess.Board(fen), max_n).items()}


def mate_depths_many(boards, max_n: int = 3, workers=None, cache=None) -> list:
    """`mate_depths` for many boards, on all CPU cores: a list of {move: n}. With `cache` (a
    path under the repo, or absolute) the result is stored there and read back when the same
    positions are asked for again. The files for notebook 12 are in git (LABELS), so that a
    fresh Colab runtime with two cores does not spend twenty minutes searching."""
    import hashlib
    import multiprocessing as mp
    import os
    fens = [b.fen() for b in boards]
    key = hashlib.sha1(("|".join(fens) + f"|{max_n}").encode()).hexdigest()
    found = None
    if cache:
        cache = Path(cache) if Path(cache).is_absolute() else REPO / cache
        if cache.exists():
            saved = json.loads(cache.read_text())
            if saved["key"] == key:
                found = [saved["found"].get(str(i), {}) for i in range(len(fens))]
    if found is None:
        jobs = [(f, max_n) for f in fens]
        workers = workers or os.cpu_count() or 1
        if workers == 1 or len(jobs) < 200:
            found = [_depths_of_fen(j) for j in jobs]
        else:
            with mp.get_context("spawn").Pool(workers) as pool:
                found = pool.map(_depths_of_fen, jobs, chunksize=64)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"key": key, "positions": len(fens), "max_n": max_n,
                                         "found": {str(i): d for i, d in enumerate(found) if d}}))
    return [{chess.Move.from_uci(u): n for u, n in d.items()} for d in found]


def without_piece(board: chess.Board, square: int):
    """A copy of `board` (no history) with the piece on `square` removed, or None if that
    leaves an illegal position (for example the side not to move in check)."""
    b = board.copy(stack=False)
    b.remove_piece_at(square)
    b.ep_square = None
    b.castling_rights = b.clean_castling_rights()
    return b if b.is_valid() else None


# --- a model with the same statistics and no structure -----------------------------------

def shuffle_weights(eng, seed: int = 0):
    """Shuffle the entries of every weight matrix of `eng`'s model in place: the same numbers
    in each tensor, none of what was learned. A probe that does as well on this model as on
    the real one is reading the input, not the computation."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in eng.model.parameters():
            if p.dim() >= 2:
                flat = p.detach().flatten().cpu()
                p.copy_(flat[torch.randperm(flat.numel(), generator=g)].view_as(p).to(p.device))
    return eng


# --- drawing -----------------------------------------------------------------------------

LINE_COLORS = ("#1a7f37", "#b35900", "#0550ae", "#8250df", "#57606a")


def line_board(ax, board: chess.Board, line=(), *, heat=None, signed=False, vmax=None, title=None, rings=()):
    """A board with the moves of `line` drawn as numbered arrows (green for the first, then
    orange, blue, ...). `heat` is 64 values in the model's frame; `rings` are real square
    indices to ring in black."""
    import matplotlib.pyplot as plt

    from .plots import heat_board
    from chessformer_lens import interp_plot as ip
    if heat is None:
        ip.draw_board(ax, board)
        if title:
            ax.set_title(title, fontsize=9)
    else:
        heat_board(ax, board, heat, title=title, signed=signed, vmax=vmax)
    for i, m in enumerate(line):
        x0, y0 = chess.square_file(m.from_square), chess.square_rank(m.from_square)
        x1, y1 = chess.square_file(m.to_square), chess.square_rank(m.to_square)
        color = LINE_COLORS[min(i, len(LINE_COLORS) - 1)]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=8,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, alpha=0.85, shrinkA=6, shrinkB=4))
        ax.text(x0 + 0.62 * (x1 - x0), y0 + 0.62 * (y1 - y0), str(i + 1), fontsize=7, color="white", ha="center",
                va="center", zorder=9, bbox=dict(boxstyle="circle,pad=0.15", fc=color, ec="none"))
    for sq in rings:
        ax.add_patch(plt.Circle((chess.square_file(sq), chess.square_rank(sq)), 0.44, fill=False, ec="black", lw=1.8, zorder=7))


# --- the move probe of notebook 11 -------------------------------------------------------

def move_table(eng, boards, n: int = 2):
    """One row per legal move of every board (under-promotions folded into the queen
    promotion): position, from and to square in the model's frame, whether the move forces
    mate within `n`, whether it gives check, its policy index."""
    import pandas as pd
    from chessformer_lens.core import canon_square
    rows = []
    for i, b in enumerate(boards):
        mates = mating_moves(b, n)
        seen = set()
        for m in b.legal_moves:
            if (m.from_square, m.to_square) in seen:
                continue
            seen.add((m.from_square, m.to_square))
            rows.append((i, canon_square(m.from_square, b.turn), canon_square(m.to_square, b.turn), m in mates,
                         b.gives_check(m), eng._move_index(b, m)))
    return pd.DataFrame(rows, columns=["position", "from", "to", "mates", "check", "index"])


def depth_table(eng, boards, depths):
    """`move_table` with the depth of the mate each move forces: `depths` is the output of
    `mate_depths_many` for the same boards. Column `depth` is 0 for a move that forces no mate
    within the search's limit. Under-promotions are folded into the queen promotion (the
    shallowest mate among them counts)."""
    import pandas as pd
    from chessformer_lens.core import canon_square
    rows = []
    for i, (b, found) in enumerate(zip(boards, depths)):
        seen = {}
        for m in b.legal_moves:
            pair = (m.from_square, m.to_square)
            n = found.get(m, 0)
            if pair in seen:
                row = rows[seen[pair]]
                if n and (row[3] == 0 or n < row[3]):
                    row[3] = n
                continue
            seen[pair] = len(rows)
            rows.append([i, canon_square(m.from_square, b.turn), canon_square(m.to_square, b.turn), n,
                         eng._move_index(b, chess.Move(m.from_square, m.to_square, chess.QUEEN if m.promotion else None))])
    return pd.DataFrame(rows, columns=["position", "from", "to", "depth", "index"])


class MoveProbe(nn.Module):
    """The policy head's shape: a low-rank product of the two squares, plus a linear term each."""
    def __init__(self, d, rank=32):
        super().__init__()
        self.A, self.B = nn.Linear(d, rank, bias=False), nn.Linear(d, rank, bias=False)
        self.a, self.b = nn.Linear(d, 1), nn.Linear(d, 1, bias=False)
        self.rank = rank
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("std", torch.ones(d))

    def forward(self, x_from, x_to):
        x_from, x_to = (x_from.float() - self.mean) / self.std, (x_to.float() - self.mean) / self.std
        return (self.A(x_from) * self.B(x_to)).sum(-1) / math.sqrt(self.rank) + self.a(x_from)[:, 0] + self.b(x_to)[:, 0]


def fit_move_probe(x_from, x_to, y, rank=32, steps=1500, batch=4096, lr=2e-3):
    """Fit a MoveProbe on moves given as their two activations, x_from and x_to (moves, d), and labels y."""
    x_from, x_to = x_from.float(), x_to.float()
    probe = MoveProbe(x_from.shape[-1], rank)
    both = torch.cat([x_from, x_to])
    probe.mean, probe.std = both.mean(0), both.std(0) + 1e-6
    weight = ((~y).sum() / y.sum()).sqrt()                       # positives are rare
    opt = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        j = torch.randint(len(y), (batch,))
        loss = F.binary_cross_entropy_with_logits(probe(x_from[j], x_to[j]), y[j].float(), pos_weight=weight)
        opt.zero_grad(); loss.backward(); opt.step()
    return probe.eval()
