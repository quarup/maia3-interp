"""Test positions. A Position is a FEN plus the UCI moves played after it, so the
board carries the history the model was trained to see (8 plies, current included)."""

from __future__ import annotations

from dataclasses import dataclass

import chess


@dataclass(frozen=True)
class Position:
    name: str
    fen: str
    moves: tuple[str, ...] = ()      # UCI moves played after `fen`; the position under study is after them
    played: str | None = None        # the move under study, UCI, in the real (unmirrored) frame
    self_elo: int | None = None      # the players' ratings, if the position comes from a game
    oppo_elo: int | None = None

    def board(self) -> chess.Board:
        b = chess.Board(self.fen)
        for m in self.moves:
            b.push_uci(m)
        return b

    def san(self) -> str | None:
        if self.played is None:
            return None
        return self.board().san(chess.Move.from_uci(self.played))


# The royal fork, the running example of the concept notebooks: White's knight on g4 goes to f6
# with check, attacking the queen on d7. No history is known for it (padded, as the released
# UCI engine does by default).
FORK = Position("royal_fork", "1r2k3/3qn3/3p4/p2P1Pp1/PpP3Np/1P3Q1P/3K1PP1/7R w - - 0 37", played="g4f6")

# Ten knight forks (chessformer_lens demo positions), FORK first.
FORKS = (
    FORK,
    Position("fork_02", "5b2/6p1/3p2k1/2p3pn/7r/8/P2NKPQ1/R6R b - - 2 25", played="h5f4"),
    Position("fork_03", "6k1/5p1p/p3p1p1/1p2n3/1P1q4/P2p2P1/3Q1N1P/6K1 b - - 2 37", played="e5f3"),
    Position("fork_04", "rn1q1knr/pb2p1b1/6p1/5pN1/1pPP3p/1P6/P1B2PPP/1RQ2RK1 w - - 2 20", played="g5e6"),
    Position("fork_05", "5r1k/3nrBp1/b1pp1n1p/p3q2P/Pp2PN2/3PB1Q1/1PP3P1/2KR3R w - - 1 22", played="f4g6"),
    Position("fork_06", "6k1/1pq2ppp/p7/3p4/1P1Nn3/P2QPP2/1B4Pb/7K b - - 1 26", played="e4f2"),
    Position("fork_07", "4r1k1/6b1/3p2pp/3Pnp2/4N2Q/6P1/P1q2P1P/4R1K1 b - - 0 26", played="e5f3"),
    Position("fork_08", "5rk1/pp5p/2p1p1p1/6N1/3PQBP1/2q4P/P7/3n3K b - - 1 25", played="d1f2"),
    Position("fork_09", "r2q1rk1/ppp3p1/3ppn1B/2b1p3/3nP3/3P2QN/PPP2PPP/RN3RK1 b - - 2 11", played="d4e2"),
    Position("fork_10", "r1b2rk1/1pp2p1p/4p1p1/2PqP3/p1nPN2B/P1PQ4/6PP/R4RK1 w - - 2 21", played="e4f6"),
)

# Two positions from 2026 Lichess blitz games, with the whole game up to them as history.
# Notebook 13 follows the information flow in them.
START = chess.STARTING_FEN

# The viewer puzzle of the Epic Chess Battles video "A Dangerous Trade"
# (https://www.youtube.com/watch?v=EuzhkWX4s_0&t=147s). Black to move after
# 19.Be3. The pawn on c2 is free and 19...Qxc2 allows a forced mate in four (20.Qd5+, because
# the queen no longer guards d5). Black played 19...Qc6. maia3-5m prefers the capture up to
# about 2200 and Qc6 above.
DANGEROUS_TRADE = Position(
    "dangerous_trade", START,
    moves=tuple("e2e4 e7e5 f1c4 d7d6 d2d3 g8f6 g1f3 f8e7 f3g5 e8g8 g5f7 f8f7 c4f7 g8f7 e1g1 c8g4 f2f3 g4h5 h2h3 h5g6 "
                "f3f4 e5f4 f1f4 f7g8 b1c3 f6h5 f4g4 h5f6 g4f4 d6d5 c3d5 f6d5 e4d5 d8d5 d1f3 d5c5 c1e3".split()),
    played="c5c6", self_elo=1327, oppo_elo=1327)

# The viewer puzzle of the Epic Chess Battles video "The Quiet Capture That Decided the Game"
# (https://www.youtube.com/watch?v=Eg-N67XGok4&t=429s). White to move after 23...exd4, with a forced mate: 24.Nxf6 uncovers the rook on h1, which has
# not moved all game, and 25.Rxh6# follows (Black can delay it one move by giving a rook on h7).
UNCOVERED_ROOK = Position(
    "uncovered_rook", START,
    moves=tuple("d2d4 d7d5 c1f4 e7e6 e2e3 g8f6 b1c3 f8d6 d1f3 d6f4 f3f4 a7a6 g1f3 b8c6 f4g3 e8g8 f1d3 f8e8 f3g5 h7h6 "
                "g5f3 d8d6 f3e5 c6b4 e1c1 b4d3 d1d3 f6e4 c3e4 d5e4 d3c3 f7f6 e5g6 d6g3 h2g3 e8d8 c3c7 g8h7 g6f4 e6e5 "
                "f4h5 c8g4 c7g7 h7h8 g7g4 e5d4".split()),
    played="h5f6", self_elo=1193, oppo_elo=1159)

# Two mate-in-2 puzzles from the Lichess puzzle database, each with the one move of history the
# database gives. Notebook 13 uses them for a forced line. In both, a knight is sacrificed with
# check and a pawn takes it.

# Puzzle 0c3Gu (https://lichess.org/training/0c3Gu). Black to move: 28...Nf3+ 29.gxf3 Qg1#. The
# pawn's capture opens the g-file, and the queen mates on g1, a square that was empty all along.
# maia3-5m's first choice at every rating (about a third to 40%).
OPENED_FILE = Position("opened_file", "6k1/2QR2p1/p6p/5pq1/5N1n/P3P2P/5PP1/1r5K w - - 0 28", moves=("h1h2",), played="h4f3")

# Puzzle 3Of9M (https://lichess.org/training/3Of9M). White to move: 27.Nh6+ gxh6 28.Qg7#. Here the
# queen mates on the square the pawn left, and the knight stood between the queen and that square.
VACATED_SQUARE = Position("vacated_square", "r2rq2k/1p1bQNpp/p3p3/8/5P2/1P6/PB4PP/5R1K b - - 8 26", moves=("h8g8",), played="f7h6")

# Unconfirmed: the numbers this position was recorded with did not reproduce, so the FEN is
# probably wrong. Do not use. See CLAUDE.md, "Test positions".
DOC_FIXTURE = Position("doc_fixture_unconfirmed", "2kr3r/ppB1bp1p/5q2/n2P4/8/2P3Q1/PP3PPP/R4RK1 b - - 0 1")

POSITIONS = {p.name: p for p in (*FORKS, DANGEROUS_TRADE, UNCOVERED_ROOK, OPENED_FILE, VACATED_SQUARE, DOC_FIXTURE)}
