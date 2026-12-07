"""A chessformer_lens MaiaEngine whose input tokens carry the board's real history.

The stock Maia-3 adapter pads the 8-ply history with copies of the current board
(the released UCI engine's default without --use-uci-history). Maia-3 was trained on
real histories, so for anything that reads activations we replay `board.move_stack`
instead, exactly as the UCI engine does with --use-uci-history: the history is the
start position of the stack and the board after each move, oldest first, the current
board last, cut to the last `cfg.history` entries. A board with no move stack gets the
same padded tokens as before."""

from __future__ import annotations

import types
from collections import deque

import chess
import torch
from chessformer_lens import MaiaEngine


def history_boards(board: chess.Board, n: int) -> list[chess.Board]:
    """The last `n` boards of the game leading to `board`, oldest first, `board` last."""
    b = board.root()
    boards = [b.copy(stack=False)]
    for mv in board.move_stack:
        b.push(mv)
        boards.append(b.copy(stack=False))
    return boards[-n:]


def history_tokens(adapter, board: chess.Board, clock=None) -> torch.Tensor:
    """(1, 64, 12*history + 1) input tensor for `board`, with its real history, on the adapter's device."""
    cfg = adapter.cfg
    base, inc, left = clock if clock is not None else (0.0, 0.0, 0.0)
    ds = adapter._m.dataset
    hist = deque((ds.tokenize_board(b) for b in history_boards(board, cfg.history)), maxlen=cfg.history)
    toks = ds.get_historical_tokens(hist, cfg, base=base, inc=inc, clk_left_before=left, clk_ponder=0.0)
    return toks.unsqueeze(0).to(adapter.device)


def load_engine(alias: str = "maia3-5m", device: str | None = None) -> MaiaEngine:
    """MaiaEngine with history-aware tokens. `device` as in chessformer_lens (None picks one;
    CHESSFORMER_DEVICE=cpu forces the CPU)."""
    eng = MaiaEngine(alias, device=device)
    adapter = eng.adapter
    adapter._board_tokens = types.MethodType(
        lambda self, board, clock=None: history_tokens(self, board, clock), adapter)
    return eng
