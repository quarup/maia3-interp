# Interpretability ideas backlog

Reading notes on prior work and a list of experiments that could extend the concept notebooks
(`notebooks/concepts/`). Started 2026-11-29. The reading notes are the project owner's; the
experiment list and the results were added alongside them.

## Reading notes: prior chess interpretability work

- **Methods for analysing Leela Chess Zero** (<https://hal.science/LIP6/hal-05321380v1>).
  A comprehensive explanation of chess models starting from basic concepts. Interpretability
  by looking at the heatmaps yielded by MCTS. Main disadvantages of heatmaps:
  - Researchers have to convert heatmaps into explanations using their own interpretation of
    why the policy model computed each decision.
  - The heatmaps only show the "from" and "to" probabilities over the next N moves, and do not
    highlight which static pieces matter. A pawn that never moves can still be critical to
    delivering checkmate. It would be highlighted by mechanistic interpretability (activations
    and attention) but is neutral in the MCTS heatmap.
- **Tracing the Thought of a Grandmaster-level Chess-Playing Transformer**
  (<https://arxiv.org/pdf/2604.10158>, code <https://github.com/JacklE0niden/Leela-SAEs>).
  Transcoders to understand the MLP sections and Lorsa to understand the attention sections.
- **Evidence of Learned Look-Ahead in a Chess-Playing Neural Network**
  (<https://leela-interp.github.io/>). Looks at the impact on the decision (log-odds
  reduction) of patching (modifying the board by adding a new piece) across transformer
  layers.
- **Understanding the learned look-ahead behavior of chess neural networks**
  (<https://arxiv.org/html/2505.21552v1>). Apparently built on the paper above.
- **Playing Dumb: How a Chess Transformer Simulates Users Across Skill Levels**
  (<https://github.com/CSSLab/maia2-skill-adaptation>). Shows that Maia-2 run for low-rated
  players still generates the high-strength concepts (checked by probes) used only by
  high-rated players.
- **Exploring Human-AI Conceptual Alignment through the Prism of Chess**
  (<https://arxiv.org/html/2510.26025v1>).
- **Increasing skill level recruits deeper attention layers in a ...**
  (<https://www.lesswrong.com/posts/HzeuyQvqN4nHHvaXc/increasing-skill-level-recruits-deeper-attention-layers-in-a>).

## Reading notes: possibly applicable recent research

- **Mechanistic shaping** (<https://www.goodfire.com/research/mechanistic-shaping/>).
- **Natural Language Autoencoders: turning Claude's thoughts into text**
  (<https://www.anthropic.com/research/natural-language-autoencoders>). In chess we can
  overcome a few of the limitations:
  - Detecting hallucinations: we can run a stronger chess engine to detect how often this
    happens.
  - Expensive computation per activation: we look at far fewer tokens, so this is not so bad.

  Potential limitations:
  - Can we fine-tune an LLM (probably open source) to generate these descriptions?
  - How do we know which layers matter? Do we have to do it for every layer? How do we
    combine thoughts across layers?
- **Partially Rewriting a Transformer in Natural Language**
  (<https://arxiv.org/abs/2501.18838>).

## Explaining a line, not a move

Chess players think in lines ("knight takes, king takes, queen comes in with mate"), while
everything in notebooks 1 to 10 explains one move at a time. The look-ahead papers above give
the template: take puzzles whose solution is a forced line m1, m2 (the reply), m3, and ask
whether the model's activations *before m1 is played* already contain m3.

What is different for Maia-3, and makes this more than a replication:

- Leela is trained on search results, so the best line is in its target. Maia is trained on
  human moves. Any look-ahead it has is whatever predicting humans required.
- Maia takes the rating as an input, so the question has a second axis: is the line
  represented at 1100 and only *used* at 1900 (the "Playing Dumb" result for concepts), or
  is it not computed at all at 1100?

### Experiments this opens up

1. **Third-move probe.** Extend to m5 on mate-in-3 puzzles, to
   non-mate tactics (the `short` and `long` puzzle themes), and to `maia3-23m`.
2. **"This move leads to mate in N" as a probe on move pairs.** For each legal move, the label
   is "forced mate in at most 2 after this move" (Stockfish or a brute-force search gives it).
   The probe reads the from-square and to-square tokens, like the policy head does. The
   interesting comparison is probe against policy: on puzzles Maia gets wrong at 1100, does
   a probe on its stream still pick out the mating move? That is the "Playing Dumb" question
   asked of a line instead of a concept.

   How it differs from the third-move probe of experiment 1:

   | | Third-move probe (1) | Per-move mate probe (2) |
   | --- | --- | --- |
   | Question asked of the stream | Where will the mating move land, two plies from now? | Which of my legal moves right now force mate? |
   | Unit labelled | A square (one answer per position) | A move (yes or no for each legal move) |
   | What the probe reads | Each square token on its own | The from-square and to-square tokens of the move, together |
   | Positions | Mate-in-2 puzzles only | Puzzles plus ordinary positions, so most moves are "no" |
   | Compared against | A shuffled-weights model | Maia's own policy on the same position |

   The model has no activations for moves, only for the 64 squares. For g4→f6 the probe takes
   the stream at g4 and the stream at f6 and outputs one score. The policy head builds a
   move's score from the same pair, so this probe has the policy head's shape with a different
   target: mate labels from a search, where the policy head was trained on what humans played.
   On one position that gives two rankings of the same legal moves from the same activations,
   one by "humans play this" and one by "this mates". Probe 1 can be satisfied by something
   cheap ("an attacked square next to their king"); probe 2 has to tell the mating move from
   look-alikes such as a check that does not mate.
3. **Position-level "there is a mate in 2 here".** Easy to train and easy to fool: mates
   correlate with surface features (exposed king, heavy pieces nearby). It needs matched
   controls, for example the same puzzle with one defender moved so the mate no longer works
   (Stockfish verifies the control).
4. **Causal version.** The look-ahead paper's main evidence is
   patching, not probing: overwrite the stream at m3's target square and see how much m1's
   log-odds drop. Their corrupted positions come from a second, weaker network disagreeing;
   ours can come from the rating (positions where 1900 finds m1 and 1100 does not).
5. **Where does the line travel?** In Leela one attention head moves information from m3's
   target square back to m1's. `eng.head_writes` and the head ablations of notebook 2 can
   look for the same thing in Maia's layers 5 to 7.
6. **Features for the line.** With the per-layer transcoders of notebook 6, find features on
   m3's target square that fire on mate-in-2 puzzles and not on controls, then draw the
   attribution graph for m1 with those features marked. This is the route to a sentence like
   "plays Qh6 because Qg7 is then mate".
7. **Static pieces that make the line work.** The MCTS-heatmap complaint in the notes: a pawn
   that never moves can be essential. Square ablation (as in notebook 11) scored for
   every square gives a map of which pieces the decision depends on, and the puzzle database
   lets us check it: remove the piece, ask Stockfish whether the mate survives.
8. **Rating and depth.** The LessWrong post claims higher skill recruits deeper attention
   layers. With the rating as an input this is one patching experiment: run at 1100, patch in
   each layer's attention output from the 1900 run, and see which layers carry the puzzle
   from unsolved to solved.

## Other directions

- **Lorsa for attention.** Notebooks 5 and 6 replace the MLPs with transcoders and leave
  attention frozen; notebook 3 takes attention apart by hand (pattern, values, edges) but
  does not learn a dictionary for it. The "Tracing the Thought" paper replaces attention too. On Maia the GAB
  bias makes attention patterns partly position-independent, which may make this easier.
- **Human-AI concept alignment.** The "Prism of Chess" paper asks whether the model's
  concepts match human ones. Our version: match SAE features to Lichess study comments or
  puzzle themes (fork, pin, skewer, back-rank mate are all labelled in the puzzle database)
  instead of to hand-written rules.
- **Puzzle themes as a concept vocabulary.** The puzzle database has about 60 themes on
  millions of positions. Notebook 4's concept matching can use them directly, and the
  natural language autoencoder of notebook 10 could describe a position with them.
- **A natural language autoencoder with a real language model** (a future notebook, needs a Colab
  GPU). On the limitations in the notes: hallucinations are checkable here because every
  claim about a position can be verified by rules or by Stockfish; one description per square
  token is 64 per position, not thousands. Open: which layer to read (notebook 1's probes
  suggest block 5 or 6 for tactics, the last block only for the move), and whether to
  describe each layer separately or train one reader on several layers at once. Notebook 10's
  "Going further" section sketches the build with a small open-weight model (LoRA, a
  soft-prompt projection for the activation, grammar-constrained or extract-and-check
  decoding to keep claims verifiable).
- **Rewriting part of Maia in natural language.** Following the "Partially Rewriting" paper:
  replace a transcoder feature's activation with a prediction made from its description alone
  (here, a rule over the board that Python evaluates) and measure the loss in policy quality.
  Chess makes the simulator exact where the paper needed an LLM to guess activations.
- **Mechanistic shaping.** Use what the features show to change training, not only to read
  the model. Needs Track G (training code for Maia-3 is not released), so it is the furthest
  away.
- **Value head.** Everything so far explains the policy. The win/draw/loss head reads a
  mean-pooled stream; probing it for "who is winning and why" is cheap and untouched.
