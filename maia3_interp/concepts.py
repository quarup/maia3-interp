"""Chess facts to compare activations and features against: yes/no concepts per square
(notebooks 1, 4, 5), piece labels, and the vocabulary of checkable claims (notebook 10)."""

from __future__ import annotations

import chess
import numpy as np
import torch
import torch.nn.functional as F
from chessformer_lens.core import canon_square


def _piece_value(piece):
    return {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}[piece.piece_type]


def square_concepts(board: chess.Board) -> dict:
    """Yes/no facts about each square, as {name: bool array (64,)} in the model's frame.

    The first three are in the input tokens; the rest have to be computed from where the
    pieces are, which is the point of probing for them."""
    me, them = board.turn, not board.turn
    c = {k: np.zeros(64, dtype=bool) for k in CONCEPTS}
    legal = list(board.legal_moves)
    legal_to = {m.to_square for m in legal}
    legal_from = {m.from_square for m in legal}
    check_to = {m.to_square for m in legal if board.gives_check(m)}
    capture_to = {m.to_square for m in legal if board.is_capture(m)}
    last_to = board.move_stack[-1].to_square if board.move_stack else None
    for sq in chess.SQUARES:
        i = canon_square(sq, board.turn)
        piece = board.piece_at(sq)
        mine = piece is not None and piece.color == me
        theirs = piece is not None and piece.color == them
        att_me, att_them = board.is_attacked_by(me, sq), board.is_attacked_by(them, sq)
        c["my piece"][i] = mine
        c["their piece"][i] = theirs
        c["my pawn"][i] = mine and piece.piece_type == chess.PAWN
        c["their last move landed here"][i] = sq == last_to
        c["I attack this square"][i] = att_me
        c["they attack this square"][i] = att_them
        c["I can move here"][i] = sq in legal_to
        c["my piece here can move"][i] = sq in legal_from
        c["I can capture here"][i] = sq in capture_to
        c["I can give check from here"][i] = sq in check_to
        c["my piece here is undefended and attacked"][i] = mine and att_them and not att_me
        c["their piece here is undefended and attacked"][i] = theirs and att_me and not att_them
        if mine and att_them:
            cheapest = min(_piece_value(board.piece_at(a)) for a in board.attackers(them, sq))
            c["my piece here is attacked by a cheaper one"][i] = cheapest < _piece_value(piece)
        c["my piece here is pinned to my king"][i] = mine and piece.piece_type != chess.KING and board.is_pinned(me, sq)
    return c


CONCEPTS = (
    "my piece", "their piece", "my pawn",                           # in the input
    "their last move landed here",                                   # in the input, one ply back
    "I attack this square", "they attack this square",               # one step of geometry
    "I can move here", "my piece here can move", "I can capture here",
    "I can give check from here",
    "my piece here is undefended and attacked", "their piece here is undefended and attacked",
    "my piece here is attacked by a cheaper one", "my piece here is pinned to my king",
)


def concept_labels(boards, names=CONCEPTS) -> torch.Tensor:
    """(N, 64, len(names)) bool tensor of `square_concepts` over many boards."""
    out = np.zeros((len(boards), 64, len(names)), dtype=bool)
    for n, b in enumerate(boards):
        c = square_concepts(b)
        for j, name in enumerate(names):
            out[n, :, j] = c[name]
    return torch.from_numpy(out)


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Area under the ROC curve: the chance that a random positive outscores a random
    negative. 0.5 is a coin flip whatever the class balance; nan if one class is missing."""
    labels = labels.bool().reshape(-1)
    scores = scores.reshape(-1).double()
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort()
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.double)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


PIECES = tuple(f"{who} {name}" for who in ("my", "their") for name in ("pawn", "knight", "bishop", "rook", "queen", "king"))


def piece_labels(boards) -> torch.Tensor:
    """(N, 64, 12) bool: which piece stands on each square, in the order of `PIECES`
    (mine first), in the model's frame."""
    out = np.zeros((len(boards), 64, 12), dtype=bool)
    for n, b in enumerate(boards):
        for sq, piece in b.piece_map().items():
            out[n, canon_square(sq, b.turn), (0 if piece.color == b.turn else 6) + piece.piece_type - 1] = True
    return torch.from_numpy(out)


# Which squares each concept is a real question on. "I can capture here" is only worth asking
# of squares holding their piece: on the rest the answer is no for a reason already in the
# input, and counting those would flatter any probe.
POPULATION = {
    "my piece": "all", "their piece": "all", "my pawn": "all", "their last move landed here": "all",
    "I attack this square": "all", "they attack this square": "all",
    "I can move here": "not my piece", "my piece here can move": "my piece",
    "I can capture here": "their piece", "I can give check from here": "not my piece",
    "my piece here is undefended and attacked": "my piece",
    "their piece here is undefended and attacked": "their piece",
    "my piece here is attacked by a cheaper one": "my piece",
    "my piece here is pinned to my king": "my piece",
}


def population_masks(labels: torch.Tensor, names=CONCEPTS) -> torch.Tensor:
    """Bool tensor shaped like `labels` (..., len(names)): the squares each concept is asked on
    (`POPULATION`). `labels` must come from `concept_labels(boards, names)`; the two piece
    columns are recomputed from it when present, so pass names that include them."""
    names = list(names)
    mine, theirs = labels[..., names.index("my piece")], labels[..., names.index("their piece")]
    pops = {"all": torch.ones_like(mine), "my piece": mine, "their piece": theirs, "not my piece": ~mine}
    return torch.stack([pops[POPULATION[n]] for n in names], dim=-1)


# --- a small language of checkable claims (notebook 10) -----------------------------------

_PIECE_NAMES = ("pawn", "knight", "bishop", "rook", "queen", "king")
_RELATIONAL = tuple(c for c in CONCEPTS if c not in ("my piece", "their piece", "my pawn"))
CLAIMS = (
    tuple(f"on the {f}-file" for f in "abcdefgh")
    + tuple(f"on my rank {r}" for r in range(1, 9))
    + ("empty",) + tuple(f"holds {p}" for p in PIECES)
    + _RELATIONAL
    + tuple(f"attacked by {who} {p}" for who in ("my", "their") for p in _PIECE_NAMES)
    + ("I am in check", "many pieces left", "few pieces left", "I am ahead in material", "I am behind in material",
       "I am rated under 1300", "I am rated over 1800", "they are rated under 1300", "they are rated over 1800")
)
_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def square_claims(board: chess.Board, self_elo: int = 1500, oppo_elo: int = 1500) -> np.ndarray:
    """Which of `CLAIMS` are true of each square: bool (64, len(CLAIMS)), in the model's frame.

    The claims are the vocabulary of notebook 10's toy language. Each is one token, and each
    can be checked against the board, which is what lets that notebook score a description
    for truth. The last nine are about the whole position and so are the same on all squares."""
    me, them = board.turn, not board.turn
    out = np.zeros((64, len(CLAIMS)), dtype=bool)
    col = {name: j for j, name in enumerate(CLAIMS)}
    concepts = square_concepts(board)
    for name in _RELATIONAL:
        out[:, col[name]] = concepts[name]
    for sq in chess.SQUARES:
        i = canon_square(sq, board.turn)
        out[i, i % 8] = True                                     # file
        out[i, 8 + i // 8] = True                                # rank, counted from my side
        piece = board.piece_at(sq)
        if piece is None:
            out[i, col["empty"]] = True
        else:
            out[i, col[f"holds {'my' if piece.color == me else 'their'} {_PIECE_NAMES[piece.piece_type - 1]}"]] = True
        for who, color in (("my", me), ("their", them)):
            for a in board.attackers(color, sq):
                out[i, col[f"attacked by {who} {_PIECE_NAMES[board.piece_type_at(a) - 1]}"]] = True
    pieces = board.piece_map().values()
    officers = sum(p.piece_type not in (chess.PAWN, chess.KING) for p in pieces)
    balance = sum(_VALUE[p.piece_type] * (1 if p.color == me else -1) for p in pieces)
    facts = {"I am in check": board.is_check(), "many pieces left": officers >= 12, "few pieces left": officers <= 5,
             "I am ahead in material": balance >= 2, "I am behind in material": balance <= -2,
             "I am rated under 1300": self_elo < 1300, "I am rated over 1800": self_elo > 1800,
             "they are rated under 1300": oppo_elo < 1300, "they are rated over 1800": oppo_elo > 1800}
    for name, value in facts.items():
        out[:, col[name]] = value
    return out


def claim_labels(boards, self_elos, oppo_elos) -> torch.Tensor:
    """(N, 64, len(CLAIMS)) bool: `square_claims` over many boards with their ratings."""
    return torch.from_numpy(np.stack([square_claims(b, s, o) for b, s, o in zip(boards, self_elos, oppo_elos)]))


# --- linear probes (written out in notebook 1) -------------------------------------------

def fit_probes(X, Y, mask, steps=300, lr=0.05, l2=1e-3):
    """Logistic-regression probes, one per column of Y. X (tokens, d), Y and mask (tokens, concepts).
    Returns a function from activations to probe outputs (tokens, concepts)."""
    mean, std = X.mean(0), X.std(0) + 1e-6
    W = torch.zeros(X.shape[1], Y.shape[1], requires_grad=True)
    b = torch.zeros(Y.shape[1], requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    Xn, Y, mask = (X - mean) / std, Y.float(), mask.float()
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(Xn @ W + b, Y, weight=mask, reduction="sum") / mask.sum() \
               + l2 * W.pow(2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    W, b = W.detach(), b.detach()
    return lambda X: ((X - mean) / std) @ W + b
