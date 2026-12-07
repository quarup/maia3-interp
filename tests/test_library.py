import chess
import pytest
import torch

from maia3_interp import FORK, load_engine
from maia3_interp import (CONCEPTS, PIECES, POPULATION, auroc, collect, concept_labels, kl_div, legal_masks,
                             piece_labels, policy_logprobs, population_masks, sq_index, sq_name, square_concepts)


@pytest.fixture(scope="module")
def eng():
    return load_engine("maia3-5m", device="cpu")


def _squares(flags, board):
    return {sq_name(i, board) for i in flags.nonzero()[0]}


def test_concepts_on_the_fork():
    b = FORK.board()
    c = square_concepts(b)
    assert set(c) == set(CONCEPTS) == set(POPULATION)
    assert _squares(c["I can give check from here"], b) == {"f6"}          # Nf6+ is the only check
    assert _squares(c["my piece"], b) == {chess.square_name(s) for s in chess.SquareSet(b.occupied_co[chess.WHITE])}
    assert "d7" in _squares(c["their piece"], b) and "f6" in _squares(c["I can move here"], b)
    assert not c["their last move landed here"].any()                      # the fixture has no history


def test_concepts_are_in_the_side_to_move_frame():
    b = chess.Board()
    b.push_san("e4")                                                        # Black to move: the board is mirrored
    c = square_concepts(b)
    assert c["my pawn"][8:16].all() and c["my pawn"].sum() == 8             # Black's pawns sit on "my" second rank
    assert _squares(c["their last move landed here"], b) == {"e4"}
    assert sq_name(sq_index("e4", b), b) == "e4"


def test_labels_and_populations():
    boards = [FORK.board(), chess.Board()]
    labels = concept_labels(boards)
    assert labels.shape == (2, 64, len(CONCEPTS)) and labels.dtype == torch.bool
    masks = population_masks(labels)
    j = CONCEPTS.index("I can capture here")
    assert torch.equal(masks[..., j], labels[..., CONCEPTS.index("their piece")])
    assert masks[..., CONCEPTS.index("they attack this square")].all()
    pieces = piece_labels(boards)
    assert pieces.shape == (2, 64, len(PIECES))
    assert pieces[1].sum() == 32 and pieces[1, :, PIECES.index("my king")].sum() == 1


def test_auroc():
    y = torch.tensor([0, 0, 1, 1])
    assert auroc(torch.tensor([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert auroc(torch.tensor([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert auroc(torch.tensor([0.1, 0.8, 0.2, 0.9]), y) == 0.75
    assert auroc(torch.tensor([0.1, 0.2]), torch.tensor([1, 1])) != auroc(torch.tensor([0.1, 0.2]), torch.tensor([1, 1]))  # nan


def test_collect_matches_the_cache(eng):
    b = FORK.board()
    acts = collect(eng, [b, chess.Board()], 1500, points=["block_03", "mlp_05"], dtype=torch.float32)
    assert acts["block_03"].shape == (2, 64, eng.arch.d_model)
    _, cache = eng.run_with_cache(b, 1500)
    assert torch.allclose(acts["block_03"][0], cache["block_03"], atol=1e-4)
    assert torch.allclose(acts["mlp_05"][0], cache["mlp_05"], atol=1e-4)


def test_policy_logprobs_and_hooks(eng):
    b = FORK.board()
    boards = [b, chess.Board()]
    masks = legal_masks(eng, boards)
    logp = policy_logprobs(eng, boards, 1500, masks=masks)
    policy = dict(eng.evaluate(b, 1500)["policy"])
    idx = eng.move_info(b, "g4f6")["idx"]
    assert abs(float(logp[0, idx].exp()) - policy["g4f6"]) < 1e-4
    assert torch.isinf(logp[0][~masks[0]]).all() and abs(float(logp[0].exp().sum()) - 1) < 1e-4
    n_hooks = len(eng.hook_points["mlp_05"]._forward_hooks)
    changed = policy_logprobs(eng, boards, 1500, masks=masks, hooks=[("mlp_05", lambda a: torch.zeros_like(a))])
    assert len(eng.hook_points["mlp_05"]._forward_hooks) == n_hooks        # hooks are removed afterwards
    kl = kl_div(logp, changed)
    assert kl.shape == (2,) and (kl > 1e-4).all()
    assert torch.allclose(kl_div(logp, logp), torch.zeros(2), atol=1e-6)
    assert torch.allclose(policy_logprobs(eng, boards, 1500, masks=masks), logp, atol=1e-5)   # and left no trace


def test_claims_on_the_fork():
    from maia3_interp import CLAIMS, claim_labels, square_claims
    b = FORK.board()
    c = square_claims(b, 1900, 1200)
    assert c.shape == (64, len(CLAIMS)) and len(set(CLAIMS)) == len(CLAIMS)
    said = lambda sq: {CLAIMS[j] for j in c[sq_index(sq, b)].nonzero()[0]}
    assert {"on the g-file", "on my rank 4", "holds my knight", "attacked by my queen"} <= said("g4")
    assert {"empty", "I can give check from here", "attacked by my knight"} <= said("f6")
    assert {"holds their queen", "attacked by their king"} <= said("d7") and "empty" not in said("d7")
    assert "I am rated over 1800" in said("a1") and "they are rated under 1300" in said("a1")
    assert (c[:, :8].sum(1) == 1).all() and (c[:, 8:16].sum(1) == 1).all() and (c[:, 16:29].sum(1) == 1).all()
    black = chess.Board()
    black.push_san("e4")                                                    # Black to move: ranks count from Black's side
    cb = square_claims(black)
    assert "on my rank 1" in {CLAIMS[j] for j in cb[sq_index("e8", black)].nonzero()[0]}
    assert claim_labels([b, black], [1500, 1500], [1500, 1500]).shape == (2, 64, len(CLAIMS))


def test_replacement_model_is_exact(eng):
    """With any transcoders at all (untrained here), the error terms make the frozen forward
    pass reproduce the real one, and a target splits exactly over its sources."""
    from maia3_interp import ReplacementModel, Transcoder, attribution_graph
    torch.manual_seed(0)
    d, n = eng.arch.d_model, eng.arch.n_layers
    tcs = {L: Transcoder(d, 64, 8).eval() for L in range(n)}
    board, move = FORK.board(), "g4f6"
    logits, _ = eng.run_with_hooks(board, 1900, return_type="logits")
    legal, idx = eng._legal_mask(board), eng.move_info(board, move)["idx"]
    real = float(logits[idx] - logits[legal].mean())
    for norms in ("frozen", "live"):
        rm = ReplacementModel(eng, tcs, board, 1900, norms=norms)
        assert rm.check() < 1e-4
        out = rm.contributions(rm.output_target(move))
        assert abs(out.value - real) < 1e-3 and abs(out.total() - out.value) < 1e-3
    frozen = ReplacementModel(eng, tcs, board, 1900)
    zero = lambda t: torch.zeros_like(t)
    with torch.no_grad():                                  # frozen norms: the constant is the target with nothing written
        at_zero = float(frozen.output_target(move)(zero(frozen.embed), [zero(w) for w in frozen.writes]))
    assert abs(frozen.contributions(frozen.output_target(move)).constant - at_zero) < 1e-3
    L, (sq, f) = n - 1, divmod(int(frozen.acts[n - 1].flatten().argmax()), 64)
    src = frozen.contributions(frozen.feature_target(L, sq, f), below=L)
    assert abs(src.value - float(frozen.acts[L][sq, f])) < 1e-3          # a live feature's activation is its pre-activation
    graph = attribution_graph(frozen, move, per_layer=2)
    assert (graph.nodes.kind == "feature").sum() == 2 * n and {"source", "target", "weight"} <= set(graph.edges.columns)


def test_move_gradients(eng):
    from maia3_interp import move_gradients
    boards = [FORK.board(), chess.Board()]
    values, grads, moves = move_gradients(eng, boards, 1500, point="mlp_07")
    logp = policy_logprobs(eng, boards, 1500)
    assert torch.equal(moves, logp.argmax(-1)) and torch.allclose(values, logp.max(-1).values, atol=1e-4)
    assert grads.shape == (2, 64, eng.arch.d_model) and grads.abs().sum() > 0
    step = 1e-2 * grads[:1] / grads[:1].norm()                          # a small step along the gradient raises the value
    moved = policy_logprobs(eng, boards[:1], 1500, hooks=[("mlp_07", lambda y: y + step.to(y))])
    assert float(moved[0, moves[0]] - values[0]) == pytest.approx(float((grads[0] * step[0]).sum()), rel=0.2)
    diff, both, _ = move_gradients(eng, boards, 1500, point=["mlp_03", "mlp_07"], moves=moves, against=moves, target="logit")
    assert set(both) == {"mlp_03", "mlp_07"} and torch.allclose(diff, torch.zeros(2)) and both["mlp_07"].abs().max() < 1e-6


def test_mate_search_and_puzzle_line():
    import chess
    from maia3_interp import can_mate, forces_mate, mating_moves, puzzle_line, without_piece
    # back-rank mate in 1, and the same idea one move deeper
    b = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    assert mating_moves(b, 1) == {chess.Move.from_uci("a1a8")}
    assert forces_mate(b, chess.Move.from_uci("a1a8"), 2) and not forces_mate(b, chess.Move.from_uci("a1a7"), 2)
    b2 = chess.Board("7k/8/5K2/8/8/8/8/Q7 w - - 0 1")                  # Kf7 Kh7, Qh1 mate
    assert not can_mate(b2, 1)
    assert forces_mate(b2, chess.Move.from_uci("f6f7"), 2)
    assert not forces_mate(b2, chess.Move.from_uci("f6e5"), 2)
    assert without_piece(b2, chess.A1) is not None and not can_mate(without_piece(b2, chess.A1), 2)
    board, line = puzzle_line({"fen": "3r2k1/5ppp/8/8/8/8/8/R3KR2 w - - 0 1", "moves": "f1b1 d8d7 b1b8 d7d8 b8d8"})
    assert board.turn == chess.BLACK and len(board.move_stack) == 1 and [m.uci() for m in line] == ["d8d7", "b1b8", "d7d8", "b8d8"]


def test_fast_mate_search_agrees_with_the_slow_one():
    import random
    import chess
    from maia3_interp import mate_depths, mate_depths_many, mating_moves
    rng = random.Random(0)
    boards = [chess.Board("rn3r2/pbppq1p1/1p2pN2/8/3P2NP/6P1/PPP1BP1R/R3K1k1 w Q - 5 18"),     # castling mates
              chess.Board("k7/2P5/1K6/8/8/8/8/8 w - - 0 1"),                                   # promotion mates
              chess.Board("7k/8/5K2/8/8/8/8/Q7 w - - 0 1")]
    while len(boards) < 250:                                           # positions from random games
        b = chess.Board()
        for _ in range(rng.randrange(20, 90)):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over():
            boards.append(b)
    assert chess.Move.from_uci("e1c1") in mate_depths(boards[0], 1) and len(mate_depths(boards[1], 1)) == 2
    found = 0
    for b in boards:
        depths = mate_depths(b, 2)
        for n in (1, 2):
            assert {m for m, k in depths.items() if k <= n} == mating_moves(b, n), b.fen()
        found += bool(depths)
    assert found > 10                                                  # the comparison is not empty
    for b in boards[:12]:
        assert set(mate_depths(b, 3)) == mating_moves(b, 3), b.fen()
    assert mate_depths_many(boards[:5], 2) == [mate_depths(b, 2) for b in boards[:5]]
