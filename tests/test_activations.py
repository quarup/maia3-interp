import pytest
import torch

from maia3_interp import FORKS, collect, load_engine


@pytest.fixture(scope="module")
def eng():
    return load_engine("maia3-5m", device="cpu")


def test_mlp_input_and_write_reconstruct_block_output(eng):
    boards = [p.board() for p in FORKS[:3]]
    layers = [0, 3, 7]
    points = [f"{kind}_{L:02d}" for L in layers for kind in ("postattn", "mlp", "block")]
    acts = collect(eng, boards, 1500, points=points, dtype=torch.float32)
    for L in layers:
        x, y = acts[f"postattn_{L:02d}"], acts[f"mlp_{L:02d}"]
        assert x.shape == (3, 64, eng.arch.d_model) and y.shape == x.shape
        blk = eng.adapter.model.transformer.layers[L]
        with torch.no_grad():
            recon = blk.norm2(x + y)                 # the block's output is norm2(x_in + y)
        assert torch.allclose(recon, acts[f"block_{L:02d}"], atol=1e-5), f"layer {L}"


def test_per_board_ratings(eng):
    boards = [FORKS[0].board()] * 2
    x = collect(eng, boards, [1000, 2000], points=["postattn_03"], dtype=torch.float32)["postattn_03"]
    assert not torch.allclose(x[0], x[1])     # the rating is in every token, so the activations differ
