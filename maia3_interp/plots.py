"""Boards with a heat map, and with arrows between squares (matplotlib, on top of
chessformer_lens.interp_plot.draw_board). Values are 64-vectors in the model's canonical
frame, as every engine tensor is; the boards are drawn with White at the bottom."""

from __future__ import annotations

import math

import chess
import matplotlib
import matplotlib.colors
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
               floor=0.05, title=None, move=None, before=None, grown=1.0):
    """A board with a signed heat per square and signed arrows between squares.

    `edges` is (64, 64) in the model's frame, `edges[i, j]` the value of the arrow from square
    `j` to square `i`. The `n_arrows` largest in size are drawn, red if positive and blue if
    negative, with width in proportion to `edge_max` (default: the largest one here); arrows
    below `floor` times `edge_max` are left out. An entry `edges[i, i]` (a square reading
    itself) is drawn as a ring. An arrow is one solid shape with a white outline, so it shows on
    squares of its own colour. `heat` is 64 values, drawn as in `heat_board(signed=True)`.

    For animation: with `before` (the edges of the frame this one grows out of), every arrow
    that is new or has visibly changed is drawn only the fraction `grown` of its way from the
    source square, on top of the arrow it replaces."""
    from chessformer_lens.core import real_square
    heat = torch.zeros(64) if heat is None else heat
    heat_board(ax, board, heat, title=title, signed=True, vmax=heat_max or (float(torch.as_tensor(heat).abs().max()) or 1.0), move=move)
    if edges is None:
        return
    e = torch.as_tensor(edges).detach().float().cpu()
    top = float(edge_max or e.abs().max() or 1.0)
    xy = lambda s: (chess.square_file(real_square(int(s), board.turn)), chess.square_rank(real_square(int(s), board.turn)))

    def chosen(table):
        """The arrows to draw from a (64, 64) table: {(i, j): value}, the largest first."""
        out = {}
        for flat in table.abs().flatten().topk(n_arrows).indices.tolist():
            i, j = divmod(flat, 64)
            if abs(float(table[i, j])) / top >= floor:
                out[(i, j)] = float(table[i, j])
        return out

    def draw(i, j, v, part=1.0):
        share = min(1.0, abs(v) / top)
        color, (x0, y0), (x1, y1) = (PUSH if v > 0 else HOLD), xy(j), xy(i)
        if i == j:
            lw = 0.8 + 3.2 * share
            ring = plt.Circle((x0, y0), 0.36, fill=False, ec=color, lw=lw, alpha=part, zorder=8)
            ring.set_path_effects([patheffects.Stroke(linewidth=lw + 2.0, foreground="white", alpha=part), patheffects.Normal()])
            ax.add_patch(ring)
            return
        # one solid polygon (shaft and a pointed head), so the white outline runs around the whole arrow
        length = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        start, stop = 0.28, 0.14                                  # leave the source square's centre, stop short of the target's
        shaft, run = 0.035 + 0.12 * share, (length - start - stop) * part
        head = min(0.3 + 0.14 * share, 0.9 * run)
        if run < 0.08:
            return
        ax.add_patch(FancyArrow(x0 + start * ux, y0 + start * uy, run * ux, run * uy, width=shaft,
                                head_width=shaft + 0.2 + 0.12 * share, head_length=head, length_includes_head=True,
                                fc=color, ec="white", lw=1.0, joinstyle="miter", zorder=8))

    now = chosen(e)
    was = chosen(torch.as_tensor(before).detach().float().cpu()) if before is not None else None
    for (i, j), v in now.items():                                # the largest drawn first, so smaller ones lie on top
        if was is None or abs(was.get((i, j), float("inf")) - v) < 0.08 * top:   # as it was, or too little changed to see
            draw(i, j, v)
        else:
            if (i, j) in was:
                draw(i, j, was[(i, j)])                           # the arrow as it was, under the one growing over it
            draw(i, j, v, part=grown)


def flow_gif(path, board: chess.Board, panels, *, title, subtitle="", move=None, shared=False, n_arrows=12, floor=0.15,
             saturate=2, red_means="increases the move's probability.", blue_means="decreases it.",
             width=7.2, dpi=110, hold=900, steps=7, step=60, last=3500, colors=256):
    """An animated GIF of a move's information flow building up, block by block.

    `panels` is a list of (label, edge_fx, heat_fx), drawn as boards side by side: `edge_fx`
    (L, 64, 64) and `heat_fx` (L, 64) are the effects of each block's attention edges and MLP
    writes (notebook 13). The picture is cumulative: for each block, first its edges are added
    to the arrows, then its MLP writes to the heat, on scales that stay fixed (the heat is capped
    so that `saturate` squares of the last frame go off the scale). With `shared` the boards use
    one arrow scale and one heat cap between them. Under the boards a row of boxes, one per
    sublayer, lights up as the picture passes it and stays lit. Under the title a line says what
    the colours mean (`red_means`, `blue_means`). Each stage is held for `hold` ms (the last for
    `last` ms) and reached over `steps` frames of `step` ms: a block's new arrows grow from
    their source square to their target, and its MLP writes cross-fade into the heat. The
    film has one palette of `colors` colours. `width` is the width of one board in inches.
    Needs Pillow. Returns the path."""
    from PIL import Image
    sums = []
    for _, edge_fx, heat_fx in panels:
        e, h = torch.as_tensor(edge_fx).float().cumsum(0), torch.as_tensor(heat_fx).float().cumsum(0)
        sums.append([e, h, float(e.abs().max()), float(h[-1].abs().sort(descending=True).values[saturate])])
    if shared:
        for k in (2, 3):
            top = max(s[k] for s in sums)
            for s in sums:
                s[k] = top
    n, boards = sums[0][0].shape[0], len(panels)
    lit, dim, now = "#34495e", "#e5e8eb", "#c0392b"
    W, H = width * boards, width * 1.27                           # the figure, in inches

    def stage(k, grown=1.0):
        """The picture after k sublayers (k = 0: nothing yet), as an RGB array. With `grown` below 1 and k an
        attention stage, that block's new arrows are drawn only part of the way and its box is part lit."""
        fig = plt.figure(figsize=(W, H), dpi=dpi)
        fig.patch.set_facecolor("white")
        fig.text(0.5, 0.972, title, ha="center", va="center", fontsize=19, fontweight="bold")
        if subtitle:
            fig.text(0.5, 0.94, subtitle, ha="center", va="center", fontsize=11.5, color="#444")
        # the colour code, with the two colour words on their own colour: laid out left to right, then centred
        pieces = [("Red", PUSH), (f" {red_means}   ", None), ("Blue", HOLD), (f" {blue_means}", None)]
        renderer, texts, x = fig.canvas.get_renderer(), [], 0.0
        for words, colour in pieces:
            t = fig.text(x, 0.903, words, ha="left", va="center", fontsize=13, fontweight="bold" if colour else "normal",
                         color="white" if colour else "#222",
                         bbox=dict(boxstyle="round,pad=0.28", fc=colour, ec="none") if colour else None)
            texts.append(t)
            x += t.get_window_extent(renderer).width / fig.bbox.width + (0.006 / boards if colour else 0.0)
        for t in texts:
            t.set_x(t.get_position()[0] + (1 - x) / 2)
        blocks, mlp = (k + 1) // 2, k // 2                        # attention layers and MLPs passed so far
        side = 0.88 / 1.27                                        # a board's height as a share of the figure's
        for b, ((label, _, _), (e, h, edge_max, cap)) in enumerate(zip(panels, sums)):
            ax = fig.add_axes(((b + 0.06) / boards, 0.15 if not label else 0.14, 0.88 / boards, side))
            edges = e[blocks - 1] if blocks else torch.zeros(64, 64)
            heat = h[mlp - 1] if mlp else torch.zeros(64)
            before = None if grown >= 1 else (e[blocks - 2] if blocks > 1 else torch.zeros(64, 64))
            flow_board(ax, board, edges, heat, n_arrows=n_arrows, floor=floor, edge_max=edge_max, heat_max=cap, move=move,
                       before=before, grown=grown)
            if label:
                ax.set_title(label, fontsize=13, pad=6)
        bar = fig.add_axes((0.5 - 0.47 / boards, 0.045, 0.94 / boards, 0.075))
        bar.set_xlim(0, n); bar.set_ylim(0, 1); bar.axis("off")
        for L in range(n):
            for half, name in enumerate(("attn", "mlp")):
                index = 2 * L + half + 1                          # this box is passed at stage `index`
                x0 = L + 0.04 + 0.46 * half
                done = index <= k
                amount = 1.0 if index < k else grown if index == k else 0.0       # how far this box is lit
                face = tuple(a + (b - a) * amount for a, b in zip(matplotlib.colors.to_rgb(dim), matplotlib.colors.to_rgb(lit)))
                bar.add_patch(plt.Rectangle((x0, 0.12), 0.44, 0.76, fc=face, lw=2.2 if index == k else 0,
                                            ec=now if index == k else "none"))
                bar.text(x0 + 0.22, 0.5, f"{name} {L}", ha="center", va="center", fontsize=7.6, color="white" if done and amount > 0.5 else "#8a9199")
        fig.text(0.5, 0.018, "Arrows: what one square tells another through attention.   Square colour: what the MLP adds on that square.",
                 ha="center", va="center", fontsize=8.6, color="#555")
        fig.canvas.draw()
        image = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(np.float32)
        plt.close(fig)
        return image

    ease = lambda t: t * t * (3 - 2 * t)                          # slow at both ends
    frames, durations, previous = [], [], None
    for k in range(2 * n + 1):
        image = stage(k)
        if k:
            for number in range(1, steps + 1):
                t = ease(number / (steps + 1))
                if k % 2:                                         # an attention stage: its arrows grow in
                    frames.append(stage(k, grown=t))
                else:                                             # an MLP stage: its heat cross-fades in
                    frames.append((1 - t) * previous + t * image)
                durations.append(step)
        frames.append(image); durations.append(last if k == 2 * n else hold)
        previous = image
    # One palette for the whole film, so that nothing flickers: a colour is always drawn with the same palette entry.
    # Most of it is found from the distinct colours of all the frames, each counted once. Counted by area, the few
    # large flat regions would take the whole palette, and the in-between shades of a fade would snap to whatever is
    # nearest (often a grey), which looks like one colour leaving before the next arrives.
    def packed(image):                                           # (..., 3) uint8 -> one integer per pixel
        image = image.astype(np.uint32)
        return (image[..., 0] << 16) | (image[..., 1] << 8) | image[..., 2]
    unpack = lambda codes: np.stack([(codes >> 16) & 255, (codes >> 8) & 255, codes & 255], axis=-1)
    # The flat colours of the picture are put in by hand, exactly: the page, the two kinds of square with no effect on
    # them (a tint there would read as a small effect), the arrows, the boxes. They are the commonest colours of the
    # first and of the last frame.
    exact = []
    for image in (frames[0], frames[-1]):
        codes, counts = np.unique(packed(image.astype(np.uint8)), return_counts=True)
        exact += [int(c) for c in codes[counts.argsort()[::-1][:14]] if int(c) not in exact]
    sample = np.concatenate([f[::2, ::2].reshape(-1, 3) for f in frames]).astype(np.uint8) & 0xF8
    distinct = np.unique(sample, axis=0)
    found = Image.fromarray(distinct[None]).quantize(colors=colors - len(exact), method=Image.Quantize.MEDIANCUT).getpalette()[:3 * (colors - len(exact))]
    table = np.concatenate([np.array(found, dtype=np.int32).reshape(-1, 3), unpack(np.array(exact, dtype=np.uint32)).astype(np.int32)])

    def indexed(image):
        """The frame as palette indices: every pixel gets the nearest palette colour, exactly."""
        codes, inverse = np.unique(packed(image.astype(np.uint8)), return_inverse=True)
        nearest = ((unpack(codes).astype(np.int32)[:, None, :] - table[None]) ** 2).sum(-1).argmin(1).astype(np.uint8)
        out = Image.fromarray(nearest[inverse].reshape(image.shape[:2]), mode="P")
        out.putpalette([int(v) for v in table.flatten()])
        return out

    images = [indexed(f) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=False)
    return path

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
