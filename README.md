# Mechanistic interpretability of Maia-3, a human-like chess transformer

By [Quarup Barreirinhas](https://www.linkedin.com/in/quarup/) ([GitHub](https://github.com/quarup))

<p align="center">
<a href="notebooks/concepts/13_information_flow.ipynb"><img src="docs/images/notebook13/royal_fork.gif" width="560" alt="An animation of a chess board. Arrows between squares and coloured squares build up over the eight blocks of the transformer, ending with three arrows into the square where a knight forks king and queen."></a><br>
<sub>How Maia-3 arrives at a knight fork, block by block: which square's information reaches which, and whether the move depends on it. From <a href="notebooks/concepts/13_information_flow.ipynb">notebook 13</a>.</sub></p>

This is a suite of mechanistic interpretability ("mech interp") experiments on the chess model [Maia-3](https://huggingface.co/collections/MaiaChess/maia3), the human-like chess transformer from the University of Toronto CSSLab (Monroe et al., [*Chessformer: A Unified Architecture for Chess Modeling*](https://arxiv.org/abs/2605.19091), ICLR 2026).

**Goal**: explain why Maia-3 chooses each move when simulating players of different ratings. The rating is an input, so the same network can be asked what a 1100 player and a 1900 player would do in the same position.

**Chess lines**, or sequences of moves, matter more the stronger the player being simulated. Maia-3 is trained to predict human moves and runs no search such as alpha-beta when it plays, so any looking ahead has to happen inside one forward pass of the transformer. Part 3 asks whether it does.

**Visualization**: Maia-3 is easy to visualize. Its 64 tokens are the 64 squares, so every activation and every attention head can be drawn on a board.

**Size**: The smallest model (5M parameters, 8 layers of 8 heads) runs in milliseconds on a laptop CPU.

## Highlights

All on the smallest model, `maia3-5m`, unless stated. Each links to the notebook that shows it.

- **A knight fork is carried by one attention edge.** The model's reasons for the move arrive on the knight's destination square as three separate edges in three blocks: that a knight can go there, that it is check, and last, that it attacks the queen ([2](notebooks/concepts/2_ablation_patching_steering.ipynb), [3](notebooks/concepts/3_attention.ipynb), [13](notebooks/concepts/13_information_flow.ipynb)).
- **The right move for a different reason than a commentator would give.** In a position from a real game, Maia-3 at a 2500 rating declines a pawn that it takes at 1300. Taking it allows a mate in four, but that is not why the model declines. Playing the other side, it begins the mate 29% of the time and plays it to the end about once in two thousand games. With the mating rook moved so that no mate exists, its choice is unchanged (19% for the capture, 65% for the better move). The squares its choice depends on are the ones a simpler threat attacks ([13](notebooks/concepts/13_information_flow.ipynb)).
- **A forced line shows up in the choice of its first move.** In a mate in two that starts with a sacrifice, the bishop that guards the mating square, which the first move does not use, sends one of the strongest edges on the board. In a second one, hiding the rook that guards the mating square from the rest of the board takes the sacrifice from 35% to 12% ([13](notebooks/concepts/13_information_flow.ipynb)).
- **The activations mark mates that the model does not play.** A small probe finds the mating move in 94% of mate-in-2 puzzles where the model's own move does in 75%. Most of that lead is an effect of puzzles: the probe also fires on winning tactics that are not mates. Retrained on positions from games, on mates that human players missed its top move mates in 62% of positions against 38% to 40% for the model's ([11](notebooks/concepts/11_lookahead.ipynb), [12](notebooks/concepts/12_mate_detector.ipynb)).
- **A negative result.** The standard attribution graph, with normalisation frozen, adds up exactly and does not predict what removing a feature does on this post-norm model ([6](notebooks/concepts/6_attribution_graphs.ipynb)).

## Scope and limits

- Almost everything is measured on the 5M model. Notebook 8 compares it with the 23M one; the 79M model is not studied.
- Several results are about one position: the fork, the two mates and the case study of notebook 13. Each notebook says which of its results come from a sample and which from a single board.
- A probe shows that something can be read from the activations, not that the model uses it. Where a claim is about use, it rests on an intervention.

## Experiments

<table>
<tr><td colspan="2"><br><b>Part 1: the basic tools.</b> Read these in order.</td></tr>
<tr><td valign="top">1</td><td><b><a href="notebooks/concepts/1_activations_probes_logit_lens.ipynb">Activations, probes, logit lens</a></b>: What is stored where?
<p align="center"><sub>The move the model would play if it stopped after each block. It settles on the knight fork (Nf6+) only in the last one.</sub><br>
<a href="notebooks/concepts/1_activations_probes_logit_lens.ipynb"><img src="docs/images/readme/01_logit_lens.png" width="520" alt="The move the model would play if it stopped after each block. It settles on the knight fork (Nf6+) only in the last one."></a></p></td></tr>
<tr><td valign="top">2</td><td><b><a href="notebooks/concepts/2_ablation_patching_steering.ipynb">Ablation, patching, steering</a></b>: What does the model actually use?
<p align="center"><sub>Patching a single attention head (layer 7, head 7) into a corrupted position restores most of the model's preference for the fork.</sub><br>
<a href="notebooks/concepts/2_ablation_patching_steering.ipynb"><img src="docs/images/readme/02_head_patching.png" width="400" alt="Patching a single attention head (layer 7, head 7) into a corrupted position restores most of the model&#x27;s preference for the fork."></a></p></td></tr>
<tr><td valign="top">3</td><td><b><a href="notebooks/concepts/3_attention.ipynb">Attention</a></b>: Where does a head look, and what does it move?
<p align="center"><sub>That head's attention from the square the knight is going to: most of it lands on the queen the knight will fork.</sub><br>
<a href="notebooks/concepts/3_attention.ipynb"><img src="docs/images/readme/03_fork_head.png" width="280" alt="That head&#x27;s attention from the square the knight is going to: most of it lands on the queen the knight will fork."></a></p></td></tr>
<tr><td valign="top">4</td><td><b><a href="notebooks/concepts/4_superposition_and_saes.ipynb">Superposition and sparse autoencoders</a></b>: What are the units of representation?
<p align="center"><sub>A sparse autoencoder feature that fires on the opponent's queen.</sub><br>
<a href="notebooks/concepts/4_superposition_and_saes.ipynb"><img src="docs/images/readme/04_sae_feature.png" width="260" alt="A sparse autoencoder feature that fires on the opponent&#x27;s queen."></a></p></td></tr>
<tr><td valign="top">5</td><td><b><a href="notebooks/concepts/5_transcoders.ipynb">Transcoders</a></b>: What does a layer compute, feature by feature?
<p align="center"><sub>The effect each transcoder feature is predicted to have on the move, against the effect of actually removing it. They agree.</sub><br>
<a href="notebooks/concepts/5_transcoders.ipynb"><img src="docs/images/readme/05_attribution_vs_ablation.png" width="320" alt="The effect each transcoder feature is predicted to have on the move, against the effect of actually removing it. They agree."></a></p></td></tr>
<tr><td colspan="2"><br><b>Part 2: putting them to work.</b> Each builds on part 1; they are mostly independent of one another.</td></tr>
<tr><td valign="top">6</td><td><b><a href="notebooks/concepts/6_attribution_graphs.ipynb">Attribution graphs</a></b>: How do features in all the layers combine into a move?
<p align="center"><sub>The score of the fork, split by the square each feature sits on: the knight, its destination, and the king and queen it attacks.</sub><br>
<a href="notebooks/concepts/6_attribution_graphs.ipynb"><img src="docs/images/readme/06_score_by_square.png" width="300" alt="The score of the fork, split by the square each feature sits on: the knight, its destination, and the king and queen it attacks."></a></p></td></tr>
<tr><td valign="top">7</td><td><b><a href="notebooks/concepts/7_rating_contrast.ipynb">Rating contrast</a></b>: What changes when the same position is played at another rating?
<p align="center"><sub>Features that encode nothing but the player's rating: some fire for weak players, others for strong ones.</sub><br>
<a href="notebooks/concepts/7_rating_contrast.ipynb"><img src="docs/images/readme/07_rating_features.png" width="400" alt="Features that encode nothing but the player&#x27;s rating: some fire for weak players, others for strong ones."></a></p></td></tr>
<tr><td valign="top">8</td><td><b><a href="notebooks/concepts/8_scaling_up.ipynb">Scaling up</a></b>: What does a bigger model change?
<p align="center"><sub>How well a single SAE feature captures each chess concept, in a small model and a larger one.</sub><br>
<a href="notebooks/concepts/8_scaling_up.ipynb"><img src="docs/images/readme/08_sae_two_models.png" width="540" alt="How well a single SAE feature captures each chess concept, in a small model and a larger one."></a></p></td></tr>
<tr><td valign="top">9</td><td><b><a href="notebooks/concepts/9_crosscoders.ipynb">Crosscoders</a></b>: Which features do two models share?
<p align="center"><sub>Features a crosscoder finds in both models (grey) or in only one (red, blue), by how well each model's activations predict them.</sub><br>
<a href="notebooks/concepts/9_crosscoders.ipynb"><img src="docs/images/readme/09_crosscoder_one_sided.png" width="330" alt="Features a crosscoder finds in both models (grey) or in only one (red, blue), by how well each model&#x27;s activations predict them."></a></p></td></tr>
<tr><td valign="top">10</td><td><b><a href="notebooks/concepts/10_natural_language_autoencoders.ipynb">Natural language autoencoders, in miniature</a></b>: Can an activation be explained in words, and do the words stay true?
<p align="center"><sub>Explaining activations in words: training for reconstruction alone (red) makes the explanations less true.</sub><br>
<a href="notebooks/concepts/10_natural_language_autoencoders.ipynb"><img src="docs/images/readme/10_nla_truthfulness.png" width="400" alt="Explaining activations in words: training for reconstruction alone (red) makes the explanations less true."></a></p></td></tr>
<tr><td colspan="2"><br><b>Part 3: lines.</b> Forced sequences of moves (short mates) instead of single moves. Read 11 first.</td></tr>
<tr><td valign="top">11</td><td><b><a href="notebooks/concepts/11_lookahead.ipynb">Look-ahead</a></b>: Does the model see the line, not only the move?
<p align="center"><sub>A mate the model's own move (orange) misses, found by a probe on its activations (green).</sub><br>
<a href="notebooks/concepts/11_lookahead.ipynb"><img src="docs/images/readme/11_probe_vs_policy.png" width="280" alt="A mate the model&#x27;s own move (orange) misses, found by a probe on its activations (green)."></a></p></td></tr>
<tr><td valign="top">12</td><td><b><a href="notebooks/concepts/12_mate_detector.ipynb">A mate detector</a></b>: Does notebook 11's mate probe hold up outside puzzles, what should it be trained on, and should mate within 1, 2 and 3 share one probe?
<p align="center"><sub>A mate a human player missed in a real game. Orange: the move played. Green: the detector's move.</sub><br>
<a href="notebooks/concepts/12_mate_detector.ipynb"><img src="docs/images/readme/12_missed_mate.png" width="280" alt="A mate a human player missed in a real game. Orange: the move played. Green: the detector&#x27;s move."></a></p></td></tr>
<tr><td colspan="2"><br><b>Part 4: the whole computation of one move.</b> Needs notebooks 2 and 3 only.</td></tr>
<tr><td valign="top">13</td><td><b><a href="notebooks/concepts/13_information_flow.ipynb">Information flow: tracing a chess move through the transformer</a></b>. How does information transfer through the chess board across the transformer blocks to the policy move?
<p align="center">
<sub>A mate in two that starts with a knight sacrifice. The bishop's line to the mating square appears as an arrow before the knight has moved.</sub><br>
<a href="notebooks/concepts/13_information_flow.ipynb"><img src="docs/images/notebook13/mate_read_off_the_arrows.gif" width="380" alt="An animation of the information flow behind the first move of a mate in two. One of the arrows runs from a bishop to the square where the queen will give mate."></a></p></td></tr>
</table>

## Related work

Notebook 13's method is not new. It applies ideas from work on language models to a chess model small enough to measure exhaustively, and draws the result on the board.

- **This model.** Monroe, Eilender, Chalmers, Tang and Anderson, [*Chessformer: A Unified Architecture for Chess Modeling*](https://arxiv.org/abs/2605.19091), ICLR 2026.
- **Look-ahead in a chess network.** Jenner, Kapur, Georgiev, Allen, Emmons and Russell, [*Evidence of Learned Look-Ahead in a Chess-Playing Neural Network*](https://arxiv.org/abs/2406.00877), 2024, on Leela Chess Zero. Notebooks 11 to 13 ask related questions of Maia-3. McGrath et al., [*Acquisition of Chess Knowledge in AlphaZero*](https://arxiv.org/abs/2111.09259), 2021, is the classic probing study.
- **Interventions on attention edges.** Geva, Bastings, Filippova and Globerson, [*Dissecting Recall of Factual Associations in Auto-Regressive Language Models*](https://arxiv.org/abs/2304.14767), EMNLP 2023, block attention between token positions and measure the effect, which is what notebook 13 does between squares.
- **Information flow as a graph.** Ferrando and Voita, [*Information Flow Routes: Automatically Interpreting Language Models at Scale*](https://arxiv.org/abs/2403.00824), 2024. Abnar and Zuidema, [*Quantifying Attention Flow in Transformers*](https://arxiv.org/abs/2005.00928), 2020, is the earlier version built on attention weights alone.
- **Patching and circuits.** Meng, Bau, Andonian and Belinkov, [*Locating and Editing Factual Associations in GPT*](https://arxiv.org/abs/2202.05262), NeurIPS 2022 (causal tracing); Wang et al., [*Interpretability in the Wild*](https://arxiv.org/abs/2211.00593), 2022 (path patching); Conmy et al., [*Towards Automated Circuit Discovery for Mechanistic Interpretability*](https://arxiv.org/abs/2304.14997), NeurIPS 2023; Syed, Rager and Conmy, [*Attribution Patching Outperforms Automated Circuit Discovery*](https://arxiv.org/abs/2310.10348), 2023 (the gradient shortcut of notebooks 2 and 13).

## Setup

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt jupyter ipykernel pytest
```

Then open a notebook and select the `.venv` kernel. The `maia3` package is not on PyPI (`requirements.txt` pins the commit) and needs `torch>=2.4`, which rules out Intel Macs. Notebooks 4 and later stream positions from the Lichess database and need `curl` and `zstd`.

Models: `maia3-5m` (8 layers × 8 heads, a laptop CPU is enough), `maia3-23m` (8 × 16) and `maia3-79m` (8 × 32). The model is selected in each notebook's config cell. The notebooks use David Litman's [`chessformer_lens`](https://github.com/chessformer-lens/chessformer_lens) for hooks and board drawing, and the official [CSSLab/maia3](https://github.com/CSSLab/maia3) package for the model code and weights.

## Background reading

- [`docs/maia3-explained.md`](docs/maia3-explained.md): Maia-3 for an ML reader: task, inputs, architecture, sizes, data, training recipe, results.
- [`docs/interp-ideas.md`](docs/interp-ideas.md): reading notes on chess interpretability papers and the backlog of experiments for the notebooks.

## Running a notebook on a Colab GPU

[`docs/colab-gpu.md`](docs/colab-gpu.md) explains how to run the notebooks on a Colab GPU from VS Code, for the steps that train something or use the larger models.

## About

This is an independent project. It is not affiliated with the University of Toronto CSSLab, whose model and code it studies and depends on.

I built it with [Claude Code](https://claude.com/claude-code), Anthropic's coding agent, as a pair programmer. I chose the questions and the positions, directed the experiments and reviewed the results; Claude wrote most of the code and text under that direction, as the commit history shows.

The code here is MIT licensed. [CSSLab/maia3](https://github.com/CSSLab/maia3) is AGPL-3 and is used as a dependency, not copied. Corrections and questions are welcome: open an issue, or reach me on [LinkedIn](https://www.linkedin.com/in/quarup/).
