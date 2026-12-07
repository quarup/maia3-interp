# Maia-3 mechanistic interpretability — project memory

Read this first. The repo is a series of concept notebooks on Maia-3 (`notebooks/concepts/`) and the library they share (`maia3_interp/`).

## What this project is

An ML hobby project (one person, part-time, one consumer GPU at most): mechanistic interpretability on Maia-3, the human-like chess transformer, taught and explored one idea per notebook. The aim is notebooks that someone learning interpretability can run on a laptop and trust, with results stated at the strength the evidence supports.

The repo began with a different aim (a chess narrator, and a feature-attribution research track whose package was called `trackh`). That work and its planning documents are not in this repo; do not restart it unless asked.

## Working rules

1. **Everything runs on CPU except training-type work.** Maia-3 5M is milliseconds per position on a laptop.
2. **Each notebook defines the idea it teaches in its own cells**, in plain PyTorch, and checks it against the model before using it.
3. **Say what a result does not show.** Readable is not used; a pattern is not an effect; a result on one motif or on puzzles is a result about that motif or about puzzles. Check on ordinary game positions before generalising.
4. **Never retype numbers from memory:** cite the doc section, the notebook output or the code line.
5. **When a claim in `docs/` conflicts with `CSSLab/maia3` code, the code wins** and the doc gets a note.
6. **Code is MIT.** `CSSLab/maia3` is AGPL-3 and is a dependency, not vendored.

## Maia-3 facts you will need (from `CSSLab/maia3` code, AGPL-3)

- `pip install maia3`; presets `maia3-5m`, `maia3-23m`, `maia3-79m` (+ `maia3-3m-ablation`); weights on Hugging Face `UofTCSSLab/Maia3-5M` etc. UCI options: `Elo`, `SelfElo`, `OppoElo`, `Temperature`, `TopP`, `MultiPV`. Pass the move list (`--use-uci-history`), not a bare FEN; a bare FEN gets its history padded with 8 copies of itself. The `chessformer_lens` Maia-3 adapter pads the same way; `maia3_interp.load_engine` overrides it to use the board's move stack.
- Input: 64 square tokens × 352 = 12 piece bits × 8 plies (current + 7) + two 128-dim rating vectors (`e = γ e_weak + (1−γ) e_strong`, `γ = (5000−k)/5000`, clamped 0–5000; the code's naming of weak/strong is inverted). Board mirrored when Black is to move. No castling / en-passant flags.
- Encoder: 8 blocks, post-norm, RMSNorm in blocks + final LayerNorm, GELU, MLP ×2, head dim 32, no QKV biases, dropout 0 (inference configs). Widths 192/256/512/1024 for 3M/5M/23M/79M. In a block: `x = norm1(x + attn(x))`, then `x = norm2(x + linear2(gelu(linear1(x))))`. The transcoder reads `norm1`'s output and predicts `linear2`'s output; `chessformer_lens` exposes them as `postattn_NN` and `mlp_NN`.
- GAB (smolgen lineage): per layer, a generator reads the block's input x (before Q/K/V), emits one code vector per head (64 for 5M, 128 larger); shared matrix `gab_shared_weight` (4096 × d3) turns codes into 64 × 64 biases added to attention logits. 5M mean-pools squares before the generator.
- Heads: policy = `W_from x_i · W_to x_j / sqrt(d)` → 4,096 logits + 256 promotion logits (= pair score + `W_promo t_j`), legality-masked to −∞, one softmax; value = mean-pool → LN → Linear(d) → ReLU → 3 logits (loss/draw/win order in code); a third "ponder" head predicts think time (ignored by UCI).
- Loss: CE(policy, one-hot human move) + 0.1 · CE(WDL, result). Accuracy: 5M 55.4%, 23M 56.6%, 79M 57.1% on the Allie test set (884,049 positions, 2022 blitz).
- Training recipe (paper): AdamW, batch 128 × 4 accumulation, lr 5e-5 → 1e-5 cosine, wd 1e-6, clip 3.5, 1,000 warmup, 1M steps, 5% history masking, AMP. Training code is **not** released; `docs/maia3-explained.md` has a build plan for it.

## Test positions

- **The running example:** the royal fork, FEN `1r2k3/3qn3/3p4/p2P1Pp1/PpP3Np/1P3Q1P/3K1PP1/7R w - - 0 37`, White plays Nf6+ (g4f6) forking the king on e8 and the queen on d7. It is `maia3_interp.FORK`; `maia3_interp.FORKS` adds nine more knight forks.
- **Two game positions with their full history (notebook 13):** `maia3_interp.DANGEROUS_TRADE`, Black to move, where `maia3-5m` prefers Qxc2 (which allows a forced mate in four) up to about 2200 and Qc6 above; it is the viewer puzzle of the video "A Dangerous Trade" (https://www.youtube.com/watch?v=EuzhkWX4s_0&t=147s). `maia3_interp.UNCOVERED_ROOK`, White to move, where Nxf6 uncovers the rook on h1 and forces mate; it is the viewer puzzle of the video "The Quiet Capture That Decided the Game" (https://www.youtube.com/watch?v=Eg-N67XGok4&t=429s).
- **Unconfirmed fixture, do not use:** `DOC_FIXTURE` in `maia3_interp/positions.py`. The move probabilities and engine scores it was recorded with did not reproduce on 2026-11-06 (`maia3-5m` at 1000 gave Rxd5 45%, Bd6 28%, Rd7 11%), so the FEN, reconstructed from a screenshot, is probably wrong.

## Repo conventions

- Python 3.11+ (the `.venv` is 3.13), `uv`, `python-chess`, `torch`, `chessformer_lens>=3.2`, and the `CSSLab/maia3` package pinned to commit `1e13597c` (not on PyPI; see `requirements.txt`).
- Logic shared between notebooks lives in the flat `maia3_interp/` package (positions, engine, data, core, concepts, dictionaries, features, graph, lines, plots), and everything is imported from its top level: `from maia3_interp import collect, load_engine`. Tests are in `tests/`; `scripts/fixture.py` prints Maia-3's top moves at a ladder of ratings with Stockfish's verdict.
- The SAE, transcoder, probe and move-probe code exists both in notebooks 1, 4, 5, 11 and in the package, and `tests/test_notebooks.py` fails if the copies differ: change both.
- Notebooks run locally on the `.venv` kernel or on a Colab GPU from VS Code (see `README.md`). Their first cell clones the repo on Colab and must be saved without output. Positions, puzzles and trained dictionaries are cached under `data/tutorial/` (not in git). Exact mate labels to depth 3 for notebook 12's positions are stored in `maia3_interp/labels/`.
- When adding cells to a notebook, keep the saved outputs of the cells that did not change: execute a scratch copy and copy over the new cells' outputs only.
- The series has thirteen notebooks, numbered 1 to 13 (the mate detector was numbered 14 until 2026-12-07). The index is in `README.md`, with one figure per notebook (copies in `docs/images/readme/`, which go stale if a notebook's figure changes): 1 to 5 are the basic tools (probes and logit lens; ablation, patching, steering; attention heads and the geometric bias; SAEs; transcoders), 6 to 10 apply them (attribution graphs; rating contrast; 5M vs 23M; crosscoders; a miniature natural language autoencoder), 11 and 12 study forced lines on short mates (11: look-ahead probes, with which pieces a mate depends on and which layers the rating acts through; 12: a stress test of the mate probe, then the probe retrained as a detector for mate within 1, 2 and 3), and 13 draws the whole computation of one move as attention edges and MLP writes, each removed from the real model in turn (it needs notebooks 2 and 3 only).

## Findings so far (on `maia3-5m`)

The fork is carried by one attention edge (f6 ← d7 in layer 7 head 7, a knight-move head), most heads' patterns stay closer to their geometric-bias-only pattern than to their content-only one, and the heads whose mean ablation costs most are sharp geometric ones (notebook 3); the geometric bias is a mix of 64 learned templates shared by all layers, its rows correlate 0.92 between positions and 0.015 within one against 0.24 and 0.55 for the content scores, the heads whose bias varies are the ones whose bias is small, and it adapts to the phase of the game in a few heads only (notebook 3); the frozen-norm attribution graph is an exact accounting but does not predict interventions on this post-norm model (notebook 6), and the rating appears as dense indicator features that are not the channel later layers read it through (notebook 7); head-ablation effects sit a third of a layer deeper at 2400 than at 800 on the ten knight forks, and slightly shallower on ordinary game positions (notebook 7); a policy-head-shaped probe for "this move forces mate in 2" finds the mate in 94% of puzzles against the policy's 75%, equally at 1100 and 1900 (notebook 11), but that lead is mostly a puzzle effect: the probe also fires on winning tactics that are not mates, and in real games its precision at two-thirds recall is 27%, AUCPR 0.40 (the stress test that opens notebook 12); trained on game positions instead, precision at the same recall is 70% and it no longer gives false positives on tactics, one shared probe serves depths 1 to 3, and on mates the players missed its top move mates in 62% of positions against the policy's 38% to 40% (notebook 12).

Notebook 13 (information flow, no transcoders): on the fork the move's reasons arrive on f6 as three edges in three blocks (g4 in block 1, e8 in block 5, d7 in block 7); effects are differences in the move's log-odds (log-probability has a ceiling at 0 and makes what holds a move back look small); the gradient estimate of an edge's effect has the right sign and underestimates the largest effects by up to a factor of two, and measuring all 32,768 edges takes half a minute, so measure; replacing a part by nothing and by its average over positions agree on large edges and disagree on MLP writes and empty squares; on `DANGEROUS_TRADE` the same edges (f3 → b7 in block 4, b7 → c6 in block 7) carry the choice at 1300 and 2500, no single edge closes more than 14% of the rating gap, and removing the mating rook does not weaken the preference for Qc6, so do not say the model avoids the capture because it sees the mate; on `UNCOVERED_ROOK` no single edge decides the move (the largest is a third of the fork's) and silencing a square in all blocks finds the h-file; on 200 game positions the top move's largest edge is worth 1.20 in log-odds in the median.

## Where the long form is

- `docs/maia3-explained.md` — Maia-3 for an ML reader: task, inputs, architecture, sizes, data, recipe, results, release status, usage snippets, open questions (several settled from the code). Its build plans for a training loop (track G) and a per-player extension (track F) are outside this repo's scope.
- `docs/colab-gpu.md` — running a notebook on a Colab GPU from VS Code.
- `docs/interp-ideas.md` — reading notes on chess interpretability papers and the backlog of experiments for the concept notebooks, including the look-ahead ("explain a line") experiments and their results.
