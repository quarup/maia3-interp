"""Positions, activations at any hook point, and batched policies with interventions.

Everything per-square is in the model's frame: square index 0..63 as the model sees it,
which is the real board when White is to move and the mirrored board when Black is ("mine"
is the side to move). `sq_name` and `sq_index` convert."""

from __future__ import annotations

from pathlib import Path

import chess
import torch
from chessformer_lens.core import canon_square, real_square

from .data import board_of, load_positions, ratings_of, sample_positions
from .engine import history_tokens

REPO = Path(__file__).resolve().parents[1]


# --- positions ---------------------------------------------------------------------------

def lichess_positions(n: int, path="data/tutorial/positions.jsonl", month: str = "2019-07"):
    """`n` positions from rated Lichess blitz games with their history and the players'
    ratings: (boards, self_elos, oppo_elos, records). Sampled once by `data.sample_positions`
    (streams the head of the month's file; needs curl and zstd) and cached at `path`."""
    path = Path(path)
    if not path.is_absolute():
        path = REPO / path
    have = sum(1 for _ in path.open()) if path.exists() else 0
    if have < n:
        sample_positions(path, n, month=month)
    recs = load_positions(path)[:n]
    boards = [board_of(r) for r in recs]
    se, oe = zip(*(ratings_of(r) for r in recs))
    return boards, list(se), list(oe), recs


# --- activations -------------------------------------------------------------------------

def forward_tokens(eng, toks: torch.Tensor, self_elos, oppo_elos=None):
    """Run the model on prebuilt tokens (B, 64, 97) with one rating pair per row.
    Returns the raw (logits_move, logits_value); the hook snapshot holds the activations."""
    model = eng.adapter.model
    dev = eng.device
    B = toks.shape[0]
    se = torch.as_tensor(self_elos, dtype=torch.long, device=dev).expand(B) if torch.as_tensor(self_elos).dim() == 0 \
        else torch.as_tensor(self_elos, dtype=torch.long, device=dev)
    oe = se if oppo_elos is None else (
        torch.as_tensor(oppo_elos, dtype=torch.long, device=dev).expand(B) if torch.as_tensor(oppo_elos).dim() == 0
        else torch.as_tensor(oppo_elos, dtype=torch.long, device=dev))
    with torch.no_grad():
        logits_move, logits_value, _ = model(toks.to(dev), se, oe)
    return logits_move, logits_value


def tokens_for(eng, boards) -> torch.Tensor:
    """Input tokens for a list of boards, with their real history."""
    return torch.cat([history_tokens(eng.adapter, b) for b in boards], dim=0)


@torch.no_grad()
def collect(eng, boards, self_elos, oppo_elos=None, points=("block_03",), batch_size=256,
            dtype=torch.float16, progress=False) -> dict:
    """Activations at the named hook points for every board: {point: (N, 64, d) on CPU}.

    Points are chessformer_lens hook names: `embed_in`, `attn_LL` and `mlp_LL` (what the
    sublayer adds), `postattn_LL` and `block_LL` (the stream after each norm), `encoder_out`.
    `self_elos` is one rating or one per board. Stored as fp16 by default to keep 9 points
    of a few thousand positions in RAM."""
    boards = list(boards)
    N = len(boards)

    def per_board(e):
        t = torch.as_tensor(e)
        return t.expand(N) if t.dim() == 0 else t

    se = per_board(self_elos)
    oe = se if oppo_elos is None else per_board(oppo_elos)
    out = {p: [] for p in points}
    for i in range(0, N, batch_size):
        forward_tokens(eng, tokens_for(eng, boards[i:i + batch_size]), se[i:i + batch_size], oe[i:i + batch_size])
        for p in points:
            out[p].append(eng._activations[p].to("cpu", dtype).clone())
        if progress and (i // batch_size) % 10 == 0:
            print(f"  {min(i + batch_size, N)}/{N} positions", flush=True)
    return {p: torch.cat(v) for p, v in out.items()}


# --- squares ---------------------------------------------------------------------------------

def sq_name(i: int, board: chess.Board) -> str:
    """The real name ('f6') of model-frame square `i` on `board`."""
    return chess.square_name(real_square(int(i), board.turn))


def sq_index(name: str, board: chess.Board) -> int:
    """The model-frame index of a real square name ('f6') on `board`."""
    return canon_square(chess.parse_square(name), board.turn)


# --- batched policies, with interventions ------------------------------------------------

def legal_masks(eng, boards) -> torch.Tensor:
    """(N, n_moves) bool: which policy indices are legal moves on each board."""
    return torch.stack([eng._legal_mask(b).cpu() for b in boards])


@torch.no_grad()
def policy_logprobs(eng, boards, self_elos, oppo_elos=None, hooks=(), masks=None, batch_size=256) -> torch.Tensor:
    """Log-probabilities over the legal moves of each board, (N, n_moves) on CPU with -inf on
    illegal moves. `hooks` are (point, fn) pairs as in `eng.run_with_hooks`: fn gets the
    batch's activation (B, 64, d) at that hook point and returns a replacement, or None."""
    boards = list(boards)
    N = len(boards)

    def per_board(e):
        t = torch.as_tensor(e)
        return t.expand(N) if t.dim() == 0 else t

    se = per_board(self_elos)
    oe = se if oppo_elos is None else per_board(oppo_elos)
    masks = legal_masks(eng, boards) if masks is None else masks
    handles = [eng.hook_points[name].register_forward_hook(eng._patch_hook(fn)) for name, fn in hooks]
    out = []
    try:
        with eng.no_capture():
            for i in range(0, N, batch_size):
                logits, _ = forward_tokens(eng, tokens_for(eng, boards[i:i + batch_size]),
                                           se[i:i + batch_size], oe[i:i + batch_size])
                out.append(logits.float().cpu())
    finally:
        for h in handles:
            h.remove()
    return torch.log_softmax(torch.cat(out).masked_fill(~masks, float("-inf")), -1)


def kl_div(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row from two (N, n_moves) log-probability tables (-inf where illegal)."""
    p = logp.exp()
    return (p * (logp - logq).masked_fill(p == 0, 0.0)).sum(-1)


# --- gradients of a move's probability ---------------------------------------------------

def move_gradients(eng, boards, self_elos, oppo_elos=None, point="mlp_07", moves=None, against=None,
                   target: str = "logp", batch_size: int = 250):
    """The gradient method of notebook 2, batched. For each board: the value of a move's
    log-probability (`target="logp"`) or raw logit (`"logit"`), its gradient with respect to
    the activation at `point` (64, d), and the move's policy index. `moves` is one policy
    index per board; by default each board's top move. With `against` (one index per board)
    the value is the difference between the two moves. `point` may be a list of hook points;
    the gradients then come back as {point: (N, 64, d)}. Returns (values (N,), grads, moves
    (N,)), all on CPU."""
    boards = list(boards)
    N = len(boards)
    points = [point] if isinstance(point, str) else list(point)

    def per_board(e):
        t = torch.as_tensor(e)
        return (t.expand(N) if t.dim() == 0 else t).to(eng.device)

    se = per_board(self_elos)
    oe = se if oppo_elos is None else per_board(oppo_elos)
    values, grads, picked = [], {p: [] for p in points}, []
    for i in range(0, N, batch_size):
        b = boards[i:i + batch_size]
        probes = {p: torch.zeros(len(b), 64, eng.arch.d_model, device=eng.device, requires_grad=True) for p in points}
        handles = [eng.hook_points[p].register_forward_hook(
            lambda module, inputs, output, probe=probes[p]: (output[0] + probe, *output[1:]) if isinstance(output, tuple) else output + probe)
            for p in points]
        try:
            with torch.enable_grad(), eng.no_capture():
                logits = eng.model(tokens_for(eng, b), se[i:i + batch_size], oe[i:i + batch_size])[0].float()
                legal = legal_masks(eng, b).to(eng.device)
                logp = torch.log_softmax(logits.masked_fill(~legal, float("-inf")), -1)
                scores = logp if target == "logp" else logits
                m = logp.argmax(-1) if moves is None else torch.as_tensor(moves[i:i + batch_size], device=eng.device)
                value = scores.gather(1, m[:, None])[:, 0]
                if against is not None:
                    value = value - scores.gather(1, torch.as_tensor(against[i:i + batch_size], device=eng.device)[:, None])[:, 0]
                for p, g in zip(points, torch.autograd.grad(value.sum(), [probes[p] for p in points])):
                    grads[p].append(g.cpu())
                values.append(value.detach().cpu()); picked.append(m.cpu())
        finally:
            for h in handles:
                h.remove()
    grads = {p: torch.cat(g) for p, g in grads.items()}
    return torch.cat(values), (grads[point] if isinstance(point, str) else grads), torch.cat(picked)
