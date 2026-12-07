"""Boards with a heat map, and with arrows between squares (matplotlib, on top of
chessformer_lens.interp_plot.draw_board). Values are 64-vectors in the model's canonical
frame, as every engine tensor is; the boards are drawn with White at the bottom."""

from __future__ import annotations

import math

import chess
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import FancyArrow
import numpy as np
import torch
from chessformer_lens import interp_plot as ip


def _seq_cmap(vmax):
    base = matplotlib.colormaps["Reds"]
    return lambda v: base(0.08 + 0.92 * min(1.0, max(0.0, v / vmax))) if vmax > 0 else base(0.08)


def _div_cmap(vabs):
    base = matplotlib.colormaps["RdBu_r"]
    return lambda v: base(0.5 + 0.5 * max(-1.0, min(1.0, v / vabs))) if vabs > 0 else base(0.5)


def heat_board(ax, board: chess.Board, values, *, title=None, query=None, signed=False, vmax=None, move=None):
    """One board with a 64-value heat. `query` rings a canonical square; `move` is a UCI string."""
    v = np.asarray(torch.as_tensor(values).detach().cpu().float().numpy(), dtype=float).reshape(64)
    if signed:
        cmap = _div_cmap(vmax or (np.abs(v).max() or 1.0))
    else:
        cmap = _seq_cmap(vmax or (v.max() or 1.0))
    mv = None
    if move is not None:
        from chessformer_lens.core import canon_square
        m = chess.Move.from_uci(move)
        pc = board.piece_at(m.from_square)
        mv = (canon_square(m.from_square, board.turn), canon_square(m.to_square, board.turn), pc.symbol() if pc else None)
    ip.draw_board(ax, board, heat=v, cmap=cmap, query=query, move=mv)
    if title:
        ax.set_title(title, fontsize=9)


PUSH, HOLD = "#c0392b", "#2471a3"      # arrows: for the move, against it


def flow_board(ax, board: chess.Board, edges=None, heat=None, *, n_arrows=8, edge_max=None, heat_max=None,
               floor=0.05, title=None, move=None):
    """A board with a signed heat per square and signed arrows between squares.

    `edges` is (64, 64) in the model's frame, `edges[i, j]` the value of the arrow from square
    `j` to square `i`. The `n_arrows` largest in size are drawn, red if positive and blue if
    negative, with width in proportion to `edge_max` (default: the largest one here); arrows
    below `floor` times `edge_max` are left out. An entry `edges[i, i]` (a square reading
    itself) is drawn as a ring. An arrow is one solid shape with a white outline, so it shows on
    squares of its own colour. `heat` is 64 values, drawn as in `heat_board(signed=True)`."""
    from chessformer_lens.core import real_square
    heat = torch.zeros(64) if heat is None else heat
    heat_board(ax, board, heat, title=title, signed=True, vmax=heat_max or (float(torch.as_tensor(heat).abs().max()) or 1.0), move=move)
    if edges is None:
        return
    e = torch.as_tensor(edges).detach().float().cpu()
    top = float(edge_max or e.abs().max() or 1.0)
    xy = lambda s: (chess.square_file(real_square(int(s), board.turn)), chess.square_rank(real_square(int(s), board.turn)))
    for flat in e.abs().flatten().topk(n_arrows).indices.tolist():     # the largest drawn first, so smaller ones lie on top
        i, j = divmod(flat, 64)
        v = float(e[i, j])
        share = min(1.0, abs(v) / top)
        if share < floor:
            continue
        color, (x0, y0), (x1, y1) = (PUSH if v > 0 else HOLD), xy(j), xy(i)
        if i == j:
            lw = 0.8 + 3.2 * share
            ring = plt.Circle((x0, y0), 0.36, fill=False, ec=color, lw=lw, zorder=8)
            ring.set_path_effects([patheffects.Stroke(linewidth=lw + 2.0, foreground="white"), patheffects.Normal()])
            ax.add_patch(ring)
        else:
            # one solid polygon (shaft and a pointed head), so the white outline runs around the whole arrow
            length = math.hypot(x1 - x0, y1 - y0)
            ux, uy = (x1 - x0) / length, (y1 - y0) / length
            start, stop = 0.28, 0.14                              # leave the source square's centre, stop short of the target's
            shaft = 0.035 + 0.12 * share
            ax.add_patch(FancyArrow(x0 + start * ux, y0 + start * uy, (length - start - stop) * ux, (length - start - stop) * uy,
                                    width=shaft, head_width=shaft + 0.2 + 0.12 * share, head_length=0.3 + 0.14 * share,
                                    length_includes_head=True, fc=color, ec="white", lw=1.0, joinstyle="miter", zorder=8))


def board_grid(board, panels, *, ncols=4, size=2.6, signed=False, shared_scale=False, move=None):
    """`panels`: list of (title, values64, query_or_None). Returns the figure."""
    n = len(panels)
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False)
    vmax = None
    if shared_scale:
        allv = np.concatenate([np.abs(np.asarray(torch.as_tensor(p[1]).float().cpu())).reshape(-1) for p in panels])
        vmax = float(allv.max()) or 1.0
    for ax, (title, vals, q) in zip(axes.flat, panels):
        heat_board(ax, board, vals, title=title, query=q, signed=signed, vmax=vmax, move=move)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def example_boards(examples, *, ncols=4, size=2.6, title=None):
    """A grid of boards with a heat each. `examples`: list of (board, values64, caption),
    values in the model's frame; the hottest square is ringed."""
    n = len(examples)
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows + (0.3 if title else 0)), squeeze=False)
    for ax, (board, vals, cap) in zip(axes.flat, examples):
        v = torch.as_tensor(vals).float()
        heat_board(ax, board, v, title=cap, query=int(v.argmax()))
    for ax in axes.flat[n:]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
