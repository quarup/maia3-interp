"""The attribution graph of notebook 6: Maia-3 on one position, rewritten as a linear network
of transcoder features.

Three substitutions turn the forward pass on a fixed position into a linear function:

  attention   keeps the pattern it had (who looks at whom, how much) as constants, so what
              each head moves is linear in the stream;
  the norms   keep the scale they applied, so each is a fixed per-dimension multiplication;
  every MLP   is replaced by what it wrote: transcoder features' activation x decoder
              direction, the decoder bias, and an error term for what the transcoder missed.

With the MLP writes as free inputs, the stream at any depth is an exact linear function of
the input embedding and those writes. So a feature's pre-activation, or a move's score, splits
exactly into one number per upstream feature, error term and input square."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import chess
import pandas as pd
import torch
from chessformer_lens.core import Conditioning

from .core import sq_name


def _rms_scale(norm, x):
    """An RMSNorm on x as the per-dimension multiplier it applied: (64, d)."""
    eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
    return norm.weight / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)


@dataclass
class Contributions:
    """How one target (a feature's pre-activation, or the output score) splits over its sources.
    `features[j]` is (64, features): layer j's feature on each square; `error[j]` (64,);
    `bias[j]` the decoder bias of layer j; `inputs` (64,) the input embedding per square;
    `constant` everything that does not depend on the position's features (biases inside
    attention, the encoder and the final norm). They sum to `value`."""
    value: float
    features: dict
    error: dict
    bias: dict
    inputs: torch.Tensor
    constant: float

    def total(self) -> float:
        return (sum(float(v.sum()) for v in self.features.values()) + sum(float(v.sum()) for v in self.error.values())
                + sum(self.bias.values()) + float(self.inputs.sum()) + self.constant)


class ReplacementModel:
    """Maia-3 on one position with attention patterns and norm scales frozen and each MLP
    replaced by its transcoder's features plus an error term."""

    def __init__(self, eng, transcoders: dict, board: chess.Board, elo, oppo_elo=None, norms: str = "frozen"):
        """`norms="frozen"` holds each normalisation at the scale it applied, which makes the
        model linear and every split exact. `norms="live"` lets the norms respond, which makes
        every number a true first-order effect of removing its source, at the cost of the
        numbers no longer adding up to the target (see notebook 6)."""
        assert norms in ("frozen", "live")
        self.norms = norms
        self.eng, self.tcs, self.board = eng, transcoders, board
        self.model = eng.model
        self.blocks = eng.model.transformer.layers
        self.n_layers = len(self.blocks)
        assert sorted(transcoders) == list(range(self.n_layers)), "one transcoder per layer"
        dev = eng.device
        cond = Conditioning.coerce(elo, oppo_elo)
        _, cache = eng.run_with_cache(board, elo, oppo_elo)
        c = {k: v.float().to(dev) for k, v in cache.items()}
        self.cache = c
        with torch.no_grad():
            self.embed = c["embed_in"]
            self.pattern, self.scale1, self.scale2 = [], [], []
            self.acts, self.error, self.writes = [], [], []
            x = self.embed
            for L, blk in enumerate(self.blocks):
                self.pattern.append(eng.adapter.decompose_attention(L, x[None], cond).pattern()[0])     # (heads, 64, 64)
                self.scale1.append(_rms_scale(blk.norm1, x + c[f"attn_{L:02d}"]))
                post, write = c[f"postattn_{L:02d}"], c[f"mlp_{L:02d}"]
                self.scale2.append(_rms_scale(blk.norm2, post + write))
                z = transcoders[L].encode(post)                                                         # (64, features)
                self.acts.append(z)
                self.error.append(write - transcoders[L].decode(z))
                self.writes.append(write)
                x = c[f"block_{L:02d}"]
            ln = self.model.transformer.norm
            self.final_std = torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + ln.eps)
            hid = self.model.proj_sq_from.out_features
            self.from0 = self.model.proj_sq_from(c["encoder_out"]) / math.sqrt(hid)                     # (64, hidden)
            self.to0 = self.model.proj_sq_to(c["encoder_out"])

    # --- the frozen forward pass -------------------------------------------------------------
    def _attention(self, L: int, x: torch.Tensor) -> torch.Tensor:
        """Layer L's attention write with its pattern held fixed: linear in x."""
        mha = self.blocks[L].self_attn.mha
        d, H = x.shape[-1], mha.num_heads
        v = x @ mha.in_proj_weight[2 * d:].T
        if mha.in_proj_bias is not None:
            v = v + mha.in_proj_bias[2 * d:]
        moved = self.pattern[L] @ v.view(64, H, d // H).transpose(0, 1)                                 # (heads, 64, d / heads)
        return mha.out_proj(moved.transpose(0, 1).reshape(64, d))

    def stream(self, embed, writes, stop: int):
        """The stream as a linear function of the input embedding and the MLP writes: the input
        of MLP `stop` (what its transcoder reads), or, for stop = n_layers, what the heads read."""
        live = self.norms == "live"
        x = embed
        for L, blk in enumerate(self.blocks):
            x = x + self._attention(L, x)
            x = blk.norm1(x) if live else x * self.scale1[L]
            if L == stop:
                return x
            x = x + writes[L]
            x = blk.norm2(x) if live else x * self.scale2[L]
        ln = self.model.transformer.norm
        return ln(x) if live else (x - x.mean(-1, keepdim=True)) / self.final_std * ln.weight + ln.bias

    @torch.no_grad()
    def check(self) -> float:
        """Largest gap between the frozen forward pass and the real one, relative to the
        activations' size. Float precision if the three substitutions are implemented right."""
        worst = 0.0
        for L in range(self.n_layers):
            got, want = self.stream(self.embed, self.writes, L), self.cache[f"postattn_{L:02d}"]
            worst = max(worst, float((got - want).abs().max() / want.abs().max()))
        got, want = self.stream(self.embed, self.writes, self.n_layers), self.cache["encoder_out"]
        return max(worst, float((got - want).abs().max() / want.abs().max()))

    # --- targets -----------------------------------------------------------------------------
    def feature_target(self, layer: int, sq: int, feature: int):
        """The pre-activation of one feature on one square, as a function of (embed, writes)."""
        tc = self.tcs[layer]

        def target(embed, writes):
            x = self.stream(embed, writes, layer)[sq]
            return ((x - tc.x_mean) / tc.x_scale) @ tc.W_enc[:, feature] + tc.b_enc[feature]
        return target

    def move_coefficients(self, move: str, against=None) -> torch.Tensor:
        """(64, 64) weights over (from, to) pairs for 'this move's logit minus the average
        logit of the moves in `against`' (UCI strings; by default every legal move)."""
        index = lambda m: self.eng.move_info(self.board, m)["idx"]
        others = self.eng._legal_mask(self.board).nonzero()[:, 0].tolist() if against is None else [index(m) for m in against]
        assert max(others + [index(move)]) < 64 * 64, "promotions are scored by an extra head this sketch leaves out"
        coeff = torch.zeros(64 * 64, device=self.eng.device)
        coeff[others] = -1.0 / len(others)
        coeff[index(move)] += 1.0
        return coeff.view(64, 64)

    def output_target(self, move: str, against=None):
        """logit(move) - mean logit of the moves in `against` (default: all legal moves), as a
        function of (embed, writes).

        A logit is a product: (from-square vector) . (to-square vector). With frozen norms,
        to keep the target linear, each side is varied with the other held at its actual
        value and the two halves are averaged, which splits the credit evenly between the two
        squares. With live norms the product is used as it is."""
        coeff = self.move_coefficients(move, against)
        hid = self.model.proj_sq_from.out_features

        def target(embed, writes):
            out = self.stream(embed, writes, self.n_layers)
            leave = self.model.proj_sq_from(out) / math.sqrt(hid)
            land = self.model.proj_sq_to(out)
            if self.norms == "live":
                return (coeff * (leave @ land.T)).sum()
            return 0.5 * (coeff * (leave @ self.to0.T + self.from0 @ land.T)).sum()
        return target

    # --- splitting a target over its sources ---------------------------------------------------
    def contributions(self, target, below: int | None = None) -> Contributions:
        """Split `target` (from `feature_target` or `output_target`) over the features, errors
        and biases of the layers below `below` (all layers by default) and the input squares."""
        n = self.n_layers if below is None else below
        embed = self.embed.clone().requires_grad_(True)
        writes = [w.clone().requires_grad_(i < n) for i, w in enumerate(self.writes)]
        with torch.enable_grad():
            value = target(embed, writes)
            grads = torch.autograd.grad(value, [embed] + writes[:n])
        g_embed, g_writes = grads[0], grads[1:]
        feats, error, bias = {}, {}, {}
        with torch.no_grad():
            for j in range(n):
                tc = self.tcs[j]
                feats[j] = (self.acts[j] * (g_writes[j] @ tc.writes().T)).cpu()                      # (64, features)
                error[j] = (self.error[j] * g_writes[j]).sum(-1).cpu()
                bias[j] = float((tc.b_dec * tc.y_scale * g_writes[j]).sum())
            inputs = (self.embed * g_embed).sum(-1).cpu()
        out = Contributions(float(value.detach()), feats, error, bias, inputs, 0.0)
        out.constant = out.value - out.total()
        return out


@dataclass
class Graph:
    """An attribution graph: `nodes` (one row per node, indexed by a short id) and `edges`
    (source, target, weight), all weights in units of the output score."""
    nodes: pd.DataFrame
    edges: pd.DataFrame
    output: Contributions
    selected: list = field(default_factory=list)


def attribution_graph(rm: ReplacementModel, move: str, against=None, per_layer: int = 4, n_inputs: int = 6, label=None) -> Graph:
    """Build a small attribution graph for `move` on the replacement model's position.

    Start from the output score and split it over every feature of every layer (its direct
    effect). Then work down from the last layer: in each layer take the `per_layer` features
    with the largest total influence so far, split each one's activation over what fed it,
    and pass its influence down to those sources in proportion. A node's **influence** is its
    direct effect on the output plus what it contributes through the selected features above
    it. `label(layer, feature)` names a feature."""
    board, n_layers = rm.board, rm.n_layers
    out = rm.contributions(rm.output_target(move, against))
    infl_feat = {j: out.features[j].clone() for j in range(n_layers)}
    infl_err = {j: out.error[j].clone() for j in range(n_layers)}
    infl_in = out.inputs.clone()
    edges, selected = [], []
    fid = lambda L, sq, f: f"L{L} {sq_name(sq, board)} #{f}"

    for L in range(n_layers - 1, -1, -1):
        flat = infl_feat[L].abs().flatten()
        for i in flat.topk(per_layer).indices.tolist():
            sq, f = divmod(i, infl_feat[L].shape[1])
            influence, act = float(infl_feat[L][sq, f]), float(rm.acts[L][sq, f])
            src = rm.contributions(rm.feature_target(L, sq, f), below=L)
            selected.append({"layer": L, "sq": sq, "feature": f, "influence": influence, "activation": act,
                             "direct": float(out.features[L][sq, f]), "sources": src})
            edges.append((fid(L, sq, f), "output", float(out.features[L][sq, f])))
            for j in range(L):                                   # pass the influence down, in proportion
                infl_feat[j] += influence * src.features[j] / act
                infl_err[j] += influence * src.error[j] / act
            infl_in += influence * src.inputs / act

    rows = [{"id": "output", "kind": "output", "layer": n_layers, "square": "", "feature": -1, "activation": out.value,
             "direct": out.value, "influence": out.value, "label": f"score of {board.san(chess.Move.from_uci(move))}"}]
    chosen = {(s["layer"], s["sq"], s["feature"]): s for s in selected}
    for (L, sq, f), s in chosen.items():
        rows.append({"id": fid(L, sq, f), "kind": "feature", "layer": L, "square": sq_name(sq, board), "feature": f,
                     "activation": s["activation"], "direct": s["direct"], "influence": float(infl_feat[L][sq, f]),
                     "label": label(L, f) if label else ""})
        for (Lj, sqj, fj) in chosen:                             # edges between selected features
            if Lj < L:
                w = s["influence"] * float(s["sources"].features[Lj][sqj, fj]) / s["activation"]
                edges.append((fid(Lj, sqj, fj), fid(L, sq, f), w))
    for j in range(n_layers):
        rows.append({"id": f"error L{j}", "kind": "error", "layer": j, "square": "", "feature": -1, "activation": float("nan"),
                     "direct": float(out.error[j].sum()), "influence": float(infl_err[j].sum()),
                     "label": "what the transcoder missed"})
        edges.append((f"error L{j}", "output", float(out.error[j].sum())))
    for sq in infl_in.abs().topk(n_inputs).indices.tolist():
        piece = board.piece_at(chess.parse_square(sq_name(sq, board)))
        name = f"input {sq_name(sq, board)}"
        rows.append({"id": name, "kind": "input", "layer": -1, "square": sq_name(sq, board), "feature": -1,
                     "activation": float("nan"), "direct": float(out.inputs[sq]), "influence": float(infl_in[sq]),
                     "label": chess.piece_name(piece.piece_type) if piece else "empty"})
        edges.append((name, "output", float(out.inputs[sq])))
        for (L, sq2, f), s in chosen.items():
            edges.append((name, fid(L, sq2, f), s["influence"] * float(s["sources"].inputs[sq]) / s["activation"]))
    graph = Graph(pd.DataFrame(rows).set_index("id"), pd.DataFrame(edges, columns=["source", "target", "weight"]), out, selected)
    graph.input_influence = infl_in
    return graph


def draw_graph(graph: Graph, n_edges: int = 45, figsize=(15, 7.5)):
    """The graph as layers left to right: input squares, the selected features of each layer,
    the output. Red edges push the move, blue ones hold it back; width is the edge's weight."""
    import matplotlib.pyplot as plt
    nodes = graph.nodes[graph.nodes.kind != "error"]
    fig, ax = plt.subplots(figsize=figsize)
    pos = {}
    for layer, group in nodes.groupby("layer"):
        group = group.sort_values("influence")
        for i, (name, row) in enumerate(group.iterrows()):
            pos[name] = (layer, (i + 0.5) / len(group))
    edges = graph.edges[graph.edges.source.isin(pos) & graph.edges.target.isin(pos)]
    edges = edges.reindex(edges.weight.abs().sort_values(ascending=False).index).head(n_edges)
    scale = float(edges.weight.abs().max()) or 1.0
    for e in edges.itertuples():
        (x0, y0), (x1, y1) = pos[e.source], pos[e.target]
        ax.plot([x0 + 0.2, x1 - 0.2], [y0, y1], color="#c0392b" if e.weight > 0 else "#2e86c1",
                lw=0.4 + 4.5 * abs(e.weight) / scale, alpha=0.25 + 0.6 * abs(e.weight) / scale, solid_capstyle="round", zorder=1)
    for name, (x, y) in pos.items():
        row = nodes.loc[name]
        face = "#fdf2e9" if row.kind == "input" else "#fef9e7" if row.kind == "output" else ("#fadbd8" if row.influence > 0 else "#d6eaf8")
        text = name.split(" ", 1)[1] if row.kind == "feature" else name
        if row.kind != "output":
            text += f"\n{str(row.label).split(' (F1')[0][:24]}\n{row.influence:+.2f}"
        else:
            text = f"{row.label}\n{row.influence:+.2f}"
        ax.text(x, y, text, ha="center", va="center", fontsize=6.6, zorder=2,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=face, edgecolor="#7f8c8d", lw=0.6))
    layers = sorted(nodes.layer.unique())
    ax.set_xticks(layers)
    ax.set_xticklabels(["input\nsquares" if L == -1 else "output" if L == max(layers) else f"MLP {L}\nfeatures" for L in layers])
    ax.set_xlim(min(layers) - 0.6, max(layers) + 0.6); ax.set_ylim(0, 1); ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig
