"""Working with a trained dictionary's features: sparse activations over many positions,
labels by matching against chess concepts (the method of notebook 4), and top examples."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .concepts import CONCEPTS, PIECES, concept_labels, piece_labels
from .core import sq_name
from .plots import example_boards

# The concepts a feature is matched against: which piece stands on the square, then the
# relational concepts of notebook 1 (minus the three that the piece labels already cover).
LABEL_NAMES = tuple(PIECES) + tuple(c for c in CONCEPTS if c not in ("my piece", "their piece", "my pawn"))


def label_truth(boards) -> torch.Tensor:
    """(positions * 64, len(LABEL_NAMES)) float 0/1: which concepts hold on each square."""
    names = list(CONCEPTS) + list(PIECES)
    both = torch.cat([concept_labels(boards), piece_labels(boards)], -1)
    return both[..., [names.index(n) for n in LABEL_NAMES]].reshape(-1, len(LABEL_NAMES)).float()


@dataclass
class FeatureActs:
    """Feature activations over positions, kept sparse: one entry per (position, square,
    feature) that fired."""
    pos: torch.Tensor
    sq: torch.Tensor
    feat: torch.Tensor
    act: torch.Tensor
    n_positions: int
    n_features: int

    @property
    def fires(self) -> torch.Tensor:
        """How many squares each feature fired on: (features,)."""
        return torch.bincount(self.feat, minlength=self.n_features).float()

    @property
    def frequency(self) -> torch.Tensor:
        """The share of all squares each feature fires on: (features,)."""
        return self.fires / (self.n_positions * 64)

    def map(self, f: int) -> torch.Tensor:
        """Feature f's activation on every square of every position: (positions, 64)."""
        sel = self.feat == f
        out = torch.zeros(self.n_positions, 64)
        out[self.pos[sel], self.sq[sel]] = self.act[sel]
        return out


@torch.no_grad()
def feature_acts(encode, x: torch.Tensor, device="cpu", chunk: int = 200) -> FeatureActs:
    """Run `encode` (an SAE's or transcoder's) over x (positions, 64, d) and keep what fired."""
    parts = [encode(x[i:i + chunk].float().to(device)).cpu().to_sparse() for i in range(0, len(x), chunk)]
    z = torch.cat(parts).coalesce()
    pos, sq, feat = z.indices()
    return FeatureActs(pos, sq, feat, z.values(), len(x), z.shape[-1])


@dataclass
class ConceptMatch:
    """Precision, recall and F1 of every feature against every concept: (features, concepts) each."""
    precision: torch.Tensor
    recall: torch.Tensor
    f1: torch.Tensor
    names: tuple = LABEL_NAMES

    def label(self, f: int, min_f1: float = 0.3) -> str:
        """The best-matching concept as text, or 'no matching concept' below `min_f1`."""
        c = int(self.f1[f].argmax())
        return f"{self.names[c]} (F1 {float(self.f1[f, c]):.2f})" if self.f1[f, c] > min_f1 else "no matching concept"

    def best_feature(self, concept: str) -> int:
        return int(self.f1[:, self.names.index(concept)].argmax())


def match_concepts(acts: FeatureActs, truth: torch.Tensor, names=LABEL_NAMES) -> ConceptMatch:
    """Score every feature against every concept. Precision: of the squares where the feature
    fires, the share where the concept holds. Recall: of the squares where the concept holds,
    the share where the feature fires. `truth` is (positions * 64, concepts), as `label_truth`."""
    both = torch.zeros(acts.n_features, truth.shape[1]).index_add_(0, acts.feat, truth[acts.pos * 64 + acts.sq])
    precision = both / acts.fires.clamp(min=1)[:, None]
    recall = both / truth.sum(0).clamp(min=1)
    return ConceptMatch(precision, recall, 2 * precision * recall / (precision + recall).clamp(min=1e-9), tuple(names))


def show_feature(acts: FeatureActs, f: int, boards, *, n: int = 8, title: str | None = None, games=None):
    """Boards where feature f fires most strongly, with its activation on every square as a
    heat map. `games` (one id per position) keeps the examples to one per game."""
    maps = acts.map(f)
    shown, seen = [], set()
    for i in maps.max(1).values.argsort(descending=True).tolist():
        if games is not None:
            if games[i] in seen:
                continue
            seen.add(games[i])
        b = boards[i]
        shown.append((b, maps[i], f"{'White' if b.turn else 'Black'} to move; {sq_name(maps[i].argmax(), b)} {float(maps[i].max()):.1f}"))
        if len(shown) == n:
            break
    return example_boards(shown, ncols=4, title=title or f"feature {f}")
