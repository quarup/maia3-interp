"""maia3_interp.engine must feed the model the same tokens as the released UCI engine with
--use-uci-history, and fall back to the padded tokens for a board with no history."""

import types

import chess
import pytest
import torch

from maia3_interp import FORK, history_boards, history_tokens, load_engine

GAME = "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5".split()  # 12 plies


@pytest.fixture(scope="module")
def eng():
    return load_engine("maia3-5m", device="cpu")


def _uci_reference(eng, moves):
    """Tokens the released UCI engine builds for `position startpos moves ...` with history on."""
    from maia3.uci import Maia3UCIEngine
    cfg = types.SimpleNamespace(**vars(eng.adapter.cfg))
    cfg.use_uci_history = True
    cfg.elo, cfg.temperature, cfg.top_p, cfg.multipv = 1500, 1.0, 1.0, 1
    ref = Maia3UCIEngine(cfg)
    ref.cmd_position("position startpos moves " + " ".join(moves))
    return ref._tokens_from_history(ref.history).unsqueeze(0)


def test_history_boards_order():
    b = chess.Board()
    for m in GAME:
        b.push_uci(m)
    hist = history_boards(b, 8)
    assert len(hist) == 8
    assert hist[-1].fen() == b.fen()
    assert all(len(x.move_stack) == 0 for x in hist)
    # the board 7 plies ago
    b7 = chess.Board()
    for m in GAME[:-7]:
        b7.push_uci(m)
    assert hist[0].fen() == b7.fen()


def test_tokens_match_uci_engine_with_history(eng):
    b = chess.Board()
    for m in GAME:
        b.push_uci(m)
    ours = history_tokens(eng.adapter, b).cpu()
    ref = _uci_reference(eng, GAME)
    assert ours.shape == ref.shape
    assert torch.equal(ours, ref)


def test_short_history_is_padded_like_uci_engine(eng):
    moves = GAME[:3]
    b = chess.Board()
    for m in moves:
        b.push_uci(m)
    assert torch.equal(history_tokens(eng.adapter, b).cpu(), _uci_reference(eng, moves))


def test_no_history_equals_padded_tokens(eng):
    b = FORK.board()
    hist = eng.adapter.tokens([b]).cpu()
    from chessformer_lens.adapters.maia3 import Maia3Adapter
    padded = Maia3Adapter._board_tokens(eng.adapter, b).cpu()   # the stock adapter's tokens
    assert torch.equal(hist, padded)


def test_history_changes_the_policy(eng):
    b = chess.Board()
    for m in GAME:
        b.push_uci(m)
    with_hist = dict(eng.evaluate(b, 1500)["policy"])
    bare = dict(eng.evaluate(chess.Board(b.fen()), 1500)["policy"])
    assert set(with_hist) == set(bare)
    assert max(abs(with_hist[u] - bare[u]) for u in bare) > 1e-4
