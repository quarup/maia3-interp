"""The sparse dictionaries the concept notebooks build, kept here so later notebooks can
import them: the SAE of notebook 4 and the transcoder of notebook 5, word for word (a test
checks the notebooks and this file agree), plus helpers to train one per layer and cache it."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import REPO, collect


class SAE(nn.Module):
    """Sparse autoencoder: x -> sparse feature activations z -> reconstruction of x."""

    def __init__(self, d, n_features, k=None):
        super().__init__()
        directions = F.normalize(torch.randn(n_features, d), dim=1)
        self.W_dec = nn.Parameter(directions.clone())            # (features, d): one unit direction per feature
        self.W_enc = nn.Parameter(directions.T.clone())          # (d, features): starts as the decoder's transpose
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.k = k
        self.register_buffer("scale", torch.tensor(1.0))         # typical size of one input coordinate, set in training

    def encode(self, x):
        z = F.relu((x / self.scale - self.b_dec) @ self.W_enc + self.b_enc)
        if self.k is not None:                                   # TopK: keep the k largest activations
            top = z.topk(self.k, dim=-1)
            z = torch.zeros_like(z).scatter_(-1, top.indices, top.values)
        return z

    def decode(self, z):
        return (z @ self.W_dec + self.b_dec) * self.scale

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


def train_sae(sae, data, steps, batch=4096, lr=1e-3, l1=0.0, device="cpu", log_every=500):
    """Train on `data`: a (tokens, d) tensor already on `device`, or a function n -> a batch of n."""
    draw = data if callable(data) else (lambda n: data[torch.randint(0, len(data), (n,), device=data.device)].float())
    sae.to(device)
    with torch.no_grad():                                        # put inputs on a standard scale
        x0 = draw(50_000).to(device)
        sae.scale.fill_(float(x0.pow(2).mean().sqrt()))
        sae.b_dec.copy_(x0.mean(0) / sae.scale)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    t0 = time.time()
    for step in range(1, steps + 1):
        x = draw(batch).to(device)
        x_hat, z = sae(x)
        mse = ((x_hat - x) / sae.scale).pow(2).sum(-1).mean()
        sparsity = z.sum(-1).mean()                              # the L1 penalty (z is non-negative)
        loss = mse + l1 * min(1.0, step / (0.2 * steps)) * sparsity
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():                                    # keep directions at unit length, so that an
            sae.W_dec.data = F.normalize(sae.W_dec.data, dim=1)  # activation is the feature's size in the input
        if log_every and (step % log_every == 0 or step == steps):
            print(f"  step {step:5d}   mse {mse.item():7.3f}   active features per token {(z > 0).float().sum(-1).mean().item():6.1f}"
                  f"   {time.time() - t0:4.0f}s", flush=True)
    return sae.eval()


class Transcoder(nn.Module):
    """MLP input x -> sparse feature activations z -> prediction of the MLP's output y."""

    def __init__(self, d, n_features, k):
        super().__init__()
        directions = F.normalize(torch.randn(n_features, d), dim=1)
        self.W_enc = nn.Parameter(directions.T.clone())          # (d, features): what each feature reads
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.W_dec = nn.Parameter(directions.clone())            # (features, d): what each feature writes
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.k = k
        self.register_buffer("x_mean", torch.zeros(d))           # input and output are different vectors,
        self.register_buffer("x_scale", torch.tensor(1.0))       # so each gets its own standardisation
        self.register_buffer("y_scale", torch.tensor(1.0))

    def encode(self, x):
        z = F.relu(((x - self.x_mean) / self.x_scale) @ self.W_enc + self.b_enc)
        top = z.topk(self.k, dim=-1)
        return torch.zeros_like(z).scatter_(-1, top.indices, top.values)

    def decode(self, z):
        return (z @ self.W_dec + self.b_dec) * self.y_scale

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    def writes(self):
        """What each feature adds to the stream per unit of activation, in the model's units: (features, d)."""
        return self.W_dec.detach() * self.y_scale


def train_transcoder(tc, x, y, steps, batch=4096, lr=1e-3, device="cpu", log_every=500):
    tc.to(device)
    with torch.no_grad():
        x0, y0 = x[:100_000].float(), y[:100_000].float()
        tc.x_mean.copy_(x0.mean(0)); tc.x_scale.fill_(float((x0 - x0.mean(0)).pow(2).mean().sqrt()))
        tc.y_scale.fill_(float(y0.pow(2).mean().sqrt())); tc.b_dec.copy_(y0.mean(0) / tc.y_scale)
    opt = torch.optim.Adam(tc.parameters(), lr=lr)
    t0 = time.time()
    for step in range(1, steps + 1):
        i = torch.randint(0, len(x), (batch,), device=x.device)
        xb, yb = x[i].float(), y[i].float()
        y_hat, z = tc(xb)
        loss = ((y_hat - yb) / tc.y_scale).pow(2).sum(-1).mean()            # <- the target is y, not x
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            tc.W_dec.data = F.normalize(tc.W_dec.data, dim=1)
        if log_every and (step % log_every == 0 or step == steps):
            print(f"  step {step:5d}   mse {loss.item():7.3f}   {time.time() - t0:4.0f}s", flush=True)
    return tc.eval()


def fvu(y_hat: torch.Tensor, y: torch.Tensor) -> float:
    """Fraction of variance unexplained: 0 is perfect, 1 is no better than predicting the mean."""
    return float((y_hat - y).pow(2).sum() / (y - y.mean(0)).pow(2).sum())


def default_device() -> str:
    """Where to train: cuda, else Apple's mps, else cpu."""
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def cache_path(kind: str, model: str, where: str, n_features: int, k: int, n_positions: int, steps: int) -> Path:
    """data/tutorial/<kind>_<model>_<where>_f<features>_k<k>_n<positions>_s<steps>.pt"""
    return REPO / "data" / "tutorial" / f"{kind}_{model}_{where}_f{n_features}_k{k}_n{n_positions}_s{steps}.pt"


def fit_transcoders(eng, layers, boards, self_elos, oppo_elos, *, n_features=2048, k=32, steps=3000,
                    n_held_out=3000, device=None, group=4, log=print) -> dict:
    """One transcoder per MLP in `layers`, trained as in notebook 5 on all but the last
    `n_held_out` positions and cached under data/tutorial/. Returns {layer: Transcoder} on the
    engine's device. Layers already cached are loaded; the rest are harvested `group` layers at
    a time (each layer's inputs and outputs for 20,000 positions take 1.3 GB as fp16)."""
    device = device or default_device()
    model, d, n = eng.arch.name, eng.arch.d_model, len(boards)
    path = lambda L: cache_path("transcoder", model, f"L{L}", n_features, k, n, steps)
    out = {}
    todo = [L for L in layers if not path(L).exists()]
    for i in range(0, len(todo), group):
        part = todo[i:i + group]
        log(f"harvesting MLP inputs and outputs for layers {part} on {n} positions ...")
        io = collect(eng, boards, self_elos, oppo_elos,
                     points=[f"{kind}_{L:02d}" for L in part for kind in ("postattn", "mlp")])
        for L in part:
            x = io[f"postattn_{L:02d}"][:n - n_held_out].reshape(-1, d).to(device)
            y = io[f"mlp_{L:02d}"][:n - n_held_out].reshape(-1, d).to(device)
            torch.manual_seed(0)
            t0 = time.time()
            tc = train_transcoder(Transcoder(d, n_features, k), x, y, steps, device=device, log_every=0)
            with torch.no_grad():
                xh, yh = (io[f"{kind}_{L:02d}"][n - n_held_out:].reshape(-1, d)[:100_000].float().to(device) for kind in ("postattn", "mlp"))
                log(f"  layer {L}: FVU {fvu(tc(xh)[0], yh):.3f} on held-out positions, trained in {time.time() - t0:.0f}s")
            path(L).parent.mkdir(parents=True, exist_ok=True)
            torch.save(tc.state_dict(), path(L))
            del x, y
        del io
    for L in layers:
        tc = Transcoder(d, n_features, k)
        tc.load_state_dict(torch.load(path(L), map_location="cpu"))
        out[L] = tc.to(eng.device).eval()
    return out


def fit_sae(eng, point, boards, self_elos, oppo_elos, *, n_features=2048, k=32, steps=3000, n_held_out=3000,
            device=None, log=print):
    """A TopK SAE on the stream at `point`, trained as in notebook 4 on all but the last
    `n_held_out` positions and cached under data/tutorial/. Returns (sae on the engine's
    device, the held-out activations (n_held_out, 64, d) as fp16)."""
    device = device or default_device()
    d, n = eng.arch.d_model, len(boards)
    path = cache_path("sae", eng.arch.name, point, n_features, k, n, steps)
    sae = SAE(d, n_features, k=k)
    if path.exists():
        sae.load_state_dict(torch.load(path, map_location="cpu"))
        held = collect(eng, boards[n - n_held_out:], self_elos[n - n_held_out:], oppo_elos[n - n_held_out:], points=[point])[point]
    else:
        log(f"harvesting {point} of {eng.arch.name} on {n} positions and training a {n_features}-feature SAE ...")
        stream = collect(eng, boards, self_elos, oppo_elos, points=[point])[point]
        held = stream[n - n_held_out:]
        torch.manual_seed(0)
        t0 = time.time()
        train_sae(sae, stream[:n - n_held_out].reshape(-1, d).to(device), steps, device=device, log_every=0)
        log(f"  trained in {time.time() - t0:.0f}s")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sae.state_dict(), path)
    return sae.to(eng.device).eval(), held
