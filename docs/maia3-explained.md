# Maia-3 Explained

Nov 2, 2026 · @Turing

For someone with ML background and no chess-model background: everything needed to understand Maia-3 well enough to build its missing training loop (track G) and a per-player extension on top of it (track F).

## What Maia-3 is

Maia-3 is a family of small transformers (5M to 79M parameters) that predict the move a human chess player of a given rating would play in a given position. It is the 2026 successor to Maia (2020) and Maia-2 (2024) from Ashton Anderson's group (CSSLab, University of Toronto), published as [Chessformer: A Unified Architecture for Chess Modeling](https://arxiv.org/abs/2605.19091) at ICLR 2026. On the standard test set it matches the human move 57.1% of the time with 79M parameters, against 52.0% for Maia-2 and 55.7% for Allie, a 355M-parameter sequence model; the 5M version reaches 55.4% and runs on a laptop CPU in milliseconds.

**Reading the paper itself?** The Paper walkthrough tab follows it section by section (every table, figure and equation named) so you can read the PDF alongside and comment on any line there; answers get folded back into this tab.

**Who is behind it.** The same lab as Maia4All, with two people on both papers: Ashton Anderson (PI) and Zhenwei Tang, first author of Maia-2 and of [Maia4All](https://arxiv.org/abs/2507.21488) and a co-author here. Maia-3's first author is Daniel Monroe, who wrote [Lc0's transformer paper](https://arxiv.org/abs/2409.12272) before this, which is where the geometric-attention lineage comes from; George Eilender and Philip Chalmers complete the Maia-3 list. Maia4All adds Difan Jiao, Eric Xue, Reid McIlroy-Young (Maia-1's first author), Jon Kleinberg (Cornell) and Siddhartha Sen (Microsoft Research). For contact that means one lab and two natural first contacts: Tang for Maia4All and the per-player evaluation protocol, Monroe for Maia-3 training code, with Anderson in copy. A public issue on [CSSLab/maia3](https://github.com/CSSLab/maia3) asking whether training code is planned is the cheapest first move; the answer is useful to everyone and tells you whether track G duplicates work already in flight.

**Is a chess-shaped architecture against the bitter lesson?** Less than it looks. Sutton's lesson is about baking in *knowledge* (hand-written features, heuristics, opening books) versus leaving room for search and learning to use compute; it has never been against *structural* priors that scale, which is why convolutions, the strongest architectural prior in vision, sat on the winning side of it. Chessformer encodes no chess knowledge: no piece values, no tactics, no openings; legality comes from the rules engine and everything else is learned. What it encodes is that the board is 64 squares with fixed pairwise geometry, and even its positional encoding is generated from the position rather than written by hand. That is the same kind of move as RoPE or relative-position bias in language models, which nobody calls anti-bitter-lesson. The evidence in this very field runs both ways and both readings are right: Allie, a generic GPT-2 over move strings, reaches 55.7% with 355M parameters and Allie 2.0 ties Maia-3-79M at 5.6B parameters on 7.9B games, so the general method does get there, exactly as the lesson predicts; but at equal compute the structured model wins by a wide margin (5M matching 355M), and the lesson is a claim about the asymptote, not about efficiency. Human-move prediction is also data-limited rather than compute-limited (there are only so many human games, and the ceiling is human inconsistency), and inductive bias matters most exactly where data is the bottleneck. Nobody has trained a multi-billion-parameter Chessformer, so whether the structured asymptote is higher is open. For this project the practical lesson is the efficiency one: on a laptop or one GPU, the structured 5M model is the tool, and the same logic says structure where data is scarce (human commentary) and scale where it is abundant.

Why it exists: engines such as Stockfish tell you the best move, but they match what a 1,200-rated human actually plays only a third of the time, and a weakened engine does not look like a weaker human. Maia models are trained on millions of human games with the player's rating as an input, so they answer a different question: not "what is good" but "what would a player like this do". That makes them the human prior behind the narrator project, behind human-like bots, and behind per-player modeling.

| Generation | Year | Shape | Conditioning | Accuracy |
| --- | --- | --- | --- | --- |
| Maia ("Maia-1") | 2020 | Nine separate Lc0-style ResNets, one per 100-point rating bin 1100–1900, \~10M each | Which model you pick | 50.8–52.9% on its own bin |
| Maia-2 | 2024 | One ResNet (12 blocks, 256 channels) plus two skill-aware attention blocks; 23M | Both players' ratings as bucket embeddings | 53.3% on its own test set, 52.0% on the Allie set |
| Maia-3 | 2026 | One encoder transformer over the 64 squares, 8 layers; 5M / 23M / 79M | Both players' ratings as continuous soft embeddings, plus 7 plies of history | 55.4 / 56.6 / 57.1% on the Allie set |

The same architecture, trained on engine self-play instead of human games, is Leela-CF: a 191M-parameter network that adds over 100 Elo to Leela Chess Zero, measured in 2,000-game matches at equal time against Leela's older convolutional nets (what the paper calls Leela-CNN), not against Stockfish. The architecture is the one Lc0's transformer nets have used since 2023; the paper is the later academic write-up. Nets of that family did beat Stockfish in TCEC Cup 11 (January 2023, a knockout) and in the Swiss 6 and 7 events, which is what the paper's "tournament victories" refers to; in the Superfinals of 2024 and 2025 Stockfish beat Lc0, and in 2026 Lc0 did not reach the Superfinal. That is the "unified" in the paper's title: one design serves both the human-prediction and the playing-strength objective.

For orientation, Leela-CF is not the strongest engine, only the strongest of its family. The top of the rating lists in 2026 is still CPU alpha-beta search with a small NNUE evaluation net: [Stockfish 19](https://stockfishchess.org/) (CCRL 40/15 about 3650; TCEC Season 29 Superfinal won 59–41) and [Reckless](https://github.com/codedeliveryservice/Reckless) (Rust, same recipe, second on the lists). Lc0 with its large transformer nets (the Chessformer family) needs a GPU and sits a step behind: it lost the 2024 and 2025 Superfinals to Stockfish and did not reach the 2026 one. The paper's "gains over prior methods in raw chess-playing ability" and "victories over Stockfish" are both true and both narrower than they sound: the +100 Elo is against Lc0's own older convolutional nets, and the victories were knockout and Swiss events in 2023. The practical point for this project: everything in the stack, Stockfish for truth and Maia-3 5M for the human prior, runs on a laptop CPU.

## The task, formally

Maia-3 is a supervised classifier. Given a position s, up to seven previous positions, and two ratings (the mover's and the opponent's), it outputs a probability distribution over the legal moves. Both ratings feed the move prediction, not only the result head: both are embedded into every square token at the input (section 3), so the policy sees them; people do play differently against weaker and stronger opponents (more speculative, trappier moves against a weaker one), and the two ratings swap roles when you roll a line forward and the other side is to move, so one model serves both sides of a rollout; the training target is the move the human actually played; the loss is cross-entropy. A second head predicts the game result (win, draw, loss) from the same encoding, with a small loss weight. There is no search, no self-play, no reward, and nothing about winning: the model is rewarded for agreeing with people, including their mistakes.

```latex
\mathcal{L} = -\log \pi_\theta(a_{\text{human}} \mid s_{t}, s_{t-1..t-7}, E_{\text{self}}, E_{\text{opp}}) \; + \; 0.1 \cdot \mathrm{CE}(v_\theta(\cdot), \text{result})
```

The two terms are the same kind of thing. Cross-entropy between a predicted distribution p and a one-hot target is exactly −log p(true class), so the formula above writes one cross-entropy as a negative log-likelihood and the other by name only out of convention (policy losses are usually written as NLL, value losses as CE or MSE). Written symmetrically:

```latex
\mathcal{L} = \mathrm{CE}\big(\pi_\theta(\cdot \mid s_t, s_{t-1..t-7}, E_{\text{self}}, E_{\text{opp}}),\ \mathbb{1}[a_{\text{human}}]\big) \; + \; 0.1 \cdot \mathrm{CE}\big(v_\theta(\cdot \mid \ldots),\ \mathbb{1}[\text{result}]\big)
```

The CE form is the more general one: it also covers a soft target (a distribution over outcomes rather than a single result), which some Lc0-style training uses for the value head; with a one-hot target the two forms are identical.

**Reading the loss, term by term.** The first term is the whole of next-move prediction; the second is a small auxiliary task on the game result.

- π\_θ is the model used as a *policy*: a function with weights θ that takes the inputs and returns a probability for every legal move. Concretely it is the 64 × 64 source–destination logit grid, masked to legal moves and passed through a softmax, so the probabilities sum to 1. π\_θ(a | …) is the probability it gives to move a.
- a\_human is the label: the move the human actually played at this point in the training game. s\_t is the current position, s\_(t−1..t−7) the up-to-seven previous positions (history), E\_self and E\_opp the two rating embeddings.
- −log π\_θ(a\_human | …) is cross-entropy against a one-hot target, the same objective as next-token prediction in a language model with "vocabulary" = legal moves. If the model gave the played move probability 0.36 the term is −log 0.36 = 1.02; 0.90 gives 0.11; 0.01 gives 4.6. Minimising it pushes probability onto the moves people play and, because the softmax must sum to 1, pulls it off the moves they do not. On the fixture position, where Maia 1000 says Rde8 36% and Nc4 6%, a game in which the human played Rde8 costs 1.02 and one with Nc4 costs 2.81.
- v\_θ(·) is the value head: a second small output on the same encoder giving three probabilities (win, draw, loss) from the mover's perspective. result is what actually happened in that game, one-hot. CE(v\_θ, result) is the same kind of term as the first, −log of the probability assigned to the true outcome.
- The 0.1 makes the result term an auxiliary signal: it shapes the shared representation (how dangerous a position is turns out to be useful context for predicting moves) without competing with the move loss. At inference you can ignore it, or read it as a human-expectation value ("a 1,500 against a 1,500 from here: 55% win"), which is a different quantity from an engine evaluation.
- Both terms are averaged over the positions in a batch (128 × 4 accumulation steps) and AdamW steps on the gradient.

What counts as success is top-1 move-matching accuracy on held-out human games, which saturates around 50–57% because humans at the same rating disagree with each other: the same position is answered differently by different 1,500s, and often by the same 1,500 on a different day. The paper notes that accuracy for low and intermediate skill appears to saturate near 50%, and that most of Maia-3's gain over Maia-2 comes at the strong end (up to 5 points for very strong play, 1.2 overall).

Three things distinguish this from the engine objective:

- The output is a *distribution*, and the whole distribution is the product: "36% play Rde8, 27% Rdg8" is what a narrator or a bot needs, not the argmax.
- Rating is an *input*, so one model covers the whole skill range and can be queried at a rating the mover does not have ("what would a 2,000 do here?").
- Legality comes from the rules engine, not the model: the 64 × 64 logit grid is masked to legal moves before the softmax at inference, so the model never has to learn what is legal, only what is likely.

## Input representation

The board is not an image here; it is a set of 64 tokens, one per square, each a vector of 352 numbers. Everything the model knows about a position is in those tokens.

**Per-square piece code.** Each square carries a 12-dimensional one-hot vector: six piece types × two colors, all zeros for an empty square. Colors are relative, not absolute: before encoding, the board is flipped so that the side to move is always at the bottom, so the twelve slots mean "my pawn, my knight, …, their king". The policy is therefore always "a move for the side to move", and the model never needs a side-to-move flag.

**History.** The current position and the previous n positions are concatenated along the feature axis of each square token, with n = 7 by default. A square's token thus holds 12 × 8 = 96 piece bits: what is on it now and what was on it one, two, …, seven plies ago. When fewer than seven earlier positions exist (early in the game), the earliest available one is repeated to fill the slots. During training, with probability 5%, a uniformly random amount of the history is blanked, so the model also works when given a bare position; the paper reports this costs under 0.05% accuracy. History is worth 1.4 points (54.0% without, 55.4% with seven plies, 55.4% with 31), which is how the model sees that a player just sacrificed, is shuffling, or is in a repetition.

**Ratings.** Two 128-dimensional "soft embeddings" are prepended to every one of the 64 tokens: one for the mover's rating, one for the opponent's. Each is an interpolation between two learned vectors, a weak anchor at rating 0 and a strong anchor at rating 5,000:

```latex
e_k = \gamma \, e_{\text{weak}} + (1-\gamma)\, e_{\text{strong}}, \qquad \gamma = \frac{5000 - k}{5000}
```

In words: the model learns exactly two 128-number vectors, e\_weak and e\_strong (the "anchors", meaning the two endpoints of a line). A rating k is turned into a mixing weight γ between 0 and 1 that says how far along that line the rating sits, and the embedding is the weighted average of the two endpoints. Rating 0 gives γ = 1, so pure e\_weak; rating 5,000 gives γ = 0, so pure e\_strong; 1,500 gives γ = 0.7, so 0.7 × e\_weak + 0.3 × e\_strong; 2,500 is the midpoint. Nobody is rated 0 or 5,000: the endpoints are chosen so that every real rating (roughly 600 to 3,200) lands strictly inside the segment, and the number 5,000 is only a scale. What "weak" and "strong" look like is not fixed by hand; the two vectors are trained like any other weights, so the model decides what the ends of the line mean. The input is linear in rating, but the behaviour need not be: the first linear layer and the attention stack can bend the segment into whatever shape the data demands (a 1,200 is not simply halfway between an 800 and a 1,600).

**Where the numbers come from.** Nothing is fitted separately and there is no line-fitting step: the four anchor vectors are ordinary weights inside the Maia-3 network (2 rating roles × 2 anchors × 128 dims = 512 parameters, which is what "2 × 2 × 128" counts). They start random and are updated by backpropagation from the move-prediction loss like every other weight; the gradient reaches them through the token, the first linear layer and the attention stack. In PyTorch terms (the released code has the same shape: two nn.Embedding(1, 128) tables, ratings clamped to 0–5,000; one quirk, it names the vector weighted by Elo/5000 "low", so the code's "low" is the strong end):

```python
class RatingEmbed(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.e_weak   = nn.Parameter(torch.randn(d) * 0.02)
        self.e_strong = nn.Parameter(torch.randn(d) * 0.02)
    def forward(self, elo):                      # elo: (batch,) float
        g = (5000.0 - elo) / 5000.0              # (batch,) mixing weight
        return g[:, None] * self.e_weak + (1 - g)[:, None] * self.e_strong   # (batch, 128)

self_embed, opp_embed = RatingEmbed(), RatingEmbed()   # the second "2"
```

The training data is the same games as everything else. Every Lichess PGN carries both players' ratings in its headers (WhiteElo, BlackElo), so every training example is (position, history, mover's rating, opponent's rating, move played): the ratings are features of each example, not a separate dataset. The anchors end up meaningful because low ratings weight e\_weak heavily and high ratings weight e\_strong, so the only way to lower the loss on 800-rated moves without hurting 2,400-rated moves is to put "what 800s do differently" into e\_weak and "what 2,400s do differently" into e\_strong. The straight line is a design choice (an inductive bias that rating is one continuous axis), not something discovered from the data.

**Why 128 numbers and not one.** First, where they go: the two rating vectors are not a separate input beside the board. They are concatenated into every one of the 64 square tokens, the same 256 numbers copied into each: token = \[96 piece bits for the current position and 7 history plies | e\_self (128) | e\_opp (128)\] = 352. So the rating is broadcast to every square before the first linear layer, and attention sees it everywhere.

Second, the honest answer: as shipped, the 128 dimensions buy no expressivity over a normalised scalar, and two scalars per square would be the right design for a ratings-only model. The vector form is inherited, not invented: Maia-2 conditioned on rating through a learned embedding table, one vector per rating bucket, and Maia-3 reduced that table to two entries with interpolation between them, keeping the vector shape so that a player vector can take its place (Maia4All). The redundancy is cheap rather than free: about 65K of the 5M model's parameters sit in the input projection's rating columns, roughly 1% of its compute, against 512 for two scalars. Expand the interpolation and e\_k = e\_weak + s · (e\_strong − e\_weak) with s = k/5000, i.e. a learned offset plus a rating-scaled learned direction. The next thing the token meets is a linear layer W, so W e\_k = (constant) + s · (another learned vector). Feeding s itself as one extra channel into the same linear layer gives exactly the same family of functions: bias plus s times a learned vector of model width. "Two integer inputs" done properly means two normalised scalars, and that is what γ is; raw Elo around 1,500 would only need rescaling first.

What the vector form buys is a slot, not capacity. Because a rating enters as a 128-dim vector, anything else of that shape can enter the same way: a per-player vector (Maia4All's idea), a style vector, or a point off the line. With a scalar there would be nowhere to put it. It also keeps the input well conditioned (unit-scale, learned offset) and matches how Maia-2 and the Lc0 code already inject conditioning. The extra parameters (512 against 2 scalars) are an over-parameterised rank-one map, which trains at least as easily; I have not seen an ablation of soft embedding against a raw scalar in the paper, and for Track G it is a one-line experiment worth running.

Concretely, for per-player signals (Track F), there are three levels of using that slot. (1) No training: at inference you can already put any 128-vector where e\_self goes, but the encoder has only ever seen points on the rating line, so an off-line vector produces undefined behaviour; not useful alone. (2) Freeze the encoder and learn one 128-vector per player by gradient descent on that player's games, entering through the slot as e\_self = e\_rating + p. Cheapest possible adaptation, 128 parameters per person, but with 20 games (about 800 positions) it overfits, and a frozen encoder only responds along directions it already uses, which is why Maia4All constrains p to a learned manifold: \~1,100 prototype vectors trained on many players, and a new player is a soft mixture of them (the Prototype Matching Network). (3) Co-train the encoder with the player vectors in the loop, which is what Maia4All actually did on Maia-2 and what the slot makes cheap: one shared model plus a small vector per person instead of a model per person. Level 3 needs the training loop, which is the dependency of F on G stated in the build plans.

**What the first linear layer is for.** It is not a layer added for the rating; it is the input projection every square token goes through anyway, mapping the 352 raw numbers per square into the model width d (192 for the 3M ablation model, 256 for the smallest released model, the 5M, up to 1,024 for the 79M), the only shape the attention blocks accept. There is no way to feed a scalar "directly" to attention: attention computes dot products between d-dim token vectors, so the rating has to be placed somewhere in those vectors first, and a linear map is the minimal way to do it. What the projection decides is *which direction* in the residual stream means "rating", chosen jointly with the directions that mean "my knight on f3", so that from layer 1 onward the query, key and value projections can mix them: rating can change which squares attend to which, and the MLP non-linearities can turn the single input axis into anything non-monotonic ("below 1,200, hanging pieces are less salient"). The real alternatives are different injection points rather than no projection: a 65th conditioning token that squares read through attention; FiLM-style scale-and-shift of every layer's activations from the rating (how diffusion transformers condition on time); or Maia-2's dedicated attention blocks over rating embeddings. Maia-3 chose the cheapest, concatenation at the input, and let the residual stream carry it to every layer; the known cost is that the rating occupies a single direction at layer 0, which the non-linear blocks have to carve if its effect is not monotonic.

**Does 352 → 256 lose information?** Not for the rating, and not really at all. A linear map from 352 to 256 can lose at most what does not fit in 256 dimensions, but the token's 352 numbers carry far fewer degrees of freedom than that: the two rating vectors are each a point on a line, so together they contribute two scalars (plus a constant), and the 96 piece bits are the rest. About 98 dimensions of real content fit into 256, or into the 3M model's 192, without any compression; whether the trained projection chooses to discard something is a different question (it is learned, and it may), but nothing forces it. The 128 nominal dimensions of a rating vector are a slot size, not an information content.

**Are the anchors shared across model sizes?** No. Each size (5M, 23M, 79M, and the 3M ablation) is trained from scratch with the same recipe and its own four anchor vectors, its own input projection and its own everything; the paper describes no sharing, distillation or warm-starting between sizes, and the released checkpoints are independent files. Sharing would be possible in principle, since the anchors live in the 128-dim input space that does not depend on d, but there is no reason to: 512 parameters that encode two scalars are the cheapest thing in the model to learn.

**Why not a separate rating token at the front.** A prefix token (the LLM habit, or a CLS token) would work, and it is a fair design; four things push the other way here. First, there is no "front": the encoder is bidirectional over an unordered set of 64 squares, so a 65th token is not at the beginning of anything, it is just one more token that every square can attend to. Second, a head start, and only a small one: with a prefix token, a head in block 1 can copy the rating into every square's residual stream, after which every later block sees it, so the cost is one block of delay out of eight plus one head's worth of attention spent on the copy; with concatenation every square carries the rating from layer 0 and the first MLP can already compute rating-dependent local features ("my hanging knight, as an 800 sees it"). That is convenience, not capability: diffusion transformers found in-context conditioning tokens competitive with other schemes, and sequence models such as Allie put the ratings into the token stream and do fine. Third, geometry: Maia-3 has no positional embeddings at all (so no, nothing is being trained per square); square identity comes from the geometric attention bias, a 64 × 64 bias generated from the position through a shared learned square-pair matrix, and a token with no square has no row or column in that matrix, so it would need special-casing there and exclusion from the 64 × 64 policy head. Fourth, lineage: Lc0's transformers encode every global fact (side to move, castling rights, rule-50 count) as per-square channels broadcast to all 64 squares, and Maia-3 keeps that convention. Note that after the first linear layer the 256 copied numbers collapse to one d-dim vector added to every token, so "concatenate into each square" is just the usual "add a global conditioning vector to all tokens" trick, the redundancy at the input is free.

So a rating is a point on a line segment in embedding space, and there are only 2 × 2 × 128 learned rating parameters in the whole model. This is the opposite of Maia-2's design (one learned embedding per rating bucket, injected through dedicated attention blocks), and it is what makes per-player extensions cheap: a "player" can be any 128-dim vector, not only a point on the line.

**Token depth.** 12 × (1 + 7) + 2 × 128 = 352 numbers per square, before the first linear layer lifts it to the model width. There is no separate positional embedding: which square a token is comes from the geometric attention bias described in the architecture section.

**What is not in the input.** Castling rights, en passant squares, the repetition count and the fifty-move counter are not encoded for Maia-3. The paper tried them on the playing-strength model (four castling flags, a repetition flag, plies since the last capture or pawn move, as extra per-token channels) and reports no noticeable change; with seven plies of history the model can see a king or rook move itself, and the rules engine handles legality anyway. For a narrator this means a position handed to Maia-3 from a bare FEN is slightly under-specified; passing the move list fixes it.

Two separate mechanisms are at work here, and it helps to keep them apart. The *mask* is absolute: at inference the rules engine (python-chess, or the engine's own move generator; not Stockfish) lists the legal moves, every other source–destination logit is set to −∞ before the softmax, and the output is always legal whatever the model thought. The *flags* are about what the model can know. Not encoding them does not mean the logits are the same whether or not a move is possible: with history the model often has the evidence anyway. En passant is possible only if the previous ply was an adjacent double pawn push, which is visible in the last history frame, so the model can learn to raise that logit exactly when it applies; castling rights lost within the last seven plies are visible the same way. What it cannot know is a right lost earlier than that, or anything at all from a bare FEN with no history. In those cases it may put probability on a move that is not available, the mask removes it, and the remaining probabilities are renormalised, so the other moves are scaled up slightly. That is a small source of noise rather than an error, and it is the reason to pass the move list (--use-uci-history) rather than a bare FEN when computing findability curves; given a bare FEN, the engine pads the history by repeating the same position eight times, so the model sees a game in which nothing has moved.

| Component | Size | Learned? |
| --- | --- | --- |
| Piece one-hot, current position | 12 per square | No |
| Piece one-hots, 7 past positions | 84 per square | No |
| Mover rating embedding | 128 | Interpolated from 2 learned vectors |
| Opponent rating embedding | 128 | Interpolated from 2 learned vectors |
| Total per square token | 352 |  |

## Architecture: the Chessformer

An encoder-only transformer over 64 tokens, with two chess-specific parts: a geometric attention bias that replaces positional embeddings, and a policy head that scores (from-square, to-square) pairs instead of a flat move vocabulary. Everything else is a standard pre-LLM-era encoder.

One thing to keep straight: what flows through the network is 64 vectors, one per square, never 4,096 move candidates. The 64 × 64 shape shows up in two computations, not in the data. Inside every attention block, each head forms a 64 × 64 matrix of attention weights (every square looking at every square), and the geometric bias is added to that matrix before its softmax; the result is used to mix the 64 square vectors and is then discarded. At the very end, the policy head forms a second 64 × 64 matrix, this time of move scores, from the final square vectors. Attention over square pairs and scoring over square pairs are the same shape by coincidence of the board, and the from–to head exploits that, but the tokens themselves are squares throughout.

&#91;embedded content: Maia-3 architecture · input to policy, with the bias and value side branches\]

**Encoder.** 8 layers in every size. Head dimension is fixed at 32, so the number of heads is the model width divided by 32 (8 heads at 256, 16 at 512, 32 at 1024). The MLP expansion factor is 2, not the usual 4. Normalization is not stated in the paper, but the released code settles it. It is post-norm (residual first, then norm), RMSNorm inside the blocks with one LayerNorm after the stack, GELU, no biases on the Q, K, V projections, and dropout 0 in every released config (models.py and model\_registry.py in CSSLab/maia3). Attention is dense over 64 tokens, so sequence length is never a cost; the whole forward pass for the 5M model is a few million multiply-adds.

**Geometric attention bias (GAB).** A plain transformer has no idea which token is which square, so it normally adds a learned per-position embedding. Chessformer instead computes, from the position itself, an additive bias for every (query square, key square) pair and every head, and adds it to the attention logits before the softmax:

```latex
\mathrm{Attn}_h = \mathrm{softmax}\!\left(\frac{Q_h K_h^{\top}}{\sqrt{d}} + B_h(s)\right) V_h, \qquad B_h(s) \in \mathbb{R}^{64 \times 64}
```

The bias is produced by a small network: project each token (the block's own input: the d-dim residual-stream vectors entering that attention layer, taken before the Q, K, V projections, not the raw 352-number tokenizer output, so each layer's bias is computed from what that layer sees) to d1 dimensions (32), flatten the 64 × d1 vector, project to d2 (128) with GELU and LayerNorm, project to h × d3 (128 per head) with GELU and LayerNorm, then a final linear map, shared across the whole model (in the code a bare matrix multiplication: no bias term and no activation after it, the code vector having just passed through GELU and LayerNorm), from d3 to 4,096 = 64 × 64 values per head. For the 5M model the first projection and flatten are replaced by average pooling (d2 = d3 = 64), which costs about 0.2 points. Because the bias is additive, FlashAttention-style kernels still apply.

**What is per head, per layer, and what is shared** (from models.py). Every layer has its own generator network (the projections and norms above), and it emits one code vector of length d3 (64 for the 5M, 128 for the 23M and 79M) for every head in that layer, computed from that layer's input tokens. So the 5M model has 8 × 8 = 64 distinct bias matrices in flight per position, one per (layer, head). The only shared part is the last step: a single matrix of shape 4,096 × d3 (gab\_shared\_weight, created once in the top-level model and handed to every layer) that turns a code into a 64 × 64 bias. Read it as a dictionary of d3 basis patterns over square pairs, learned once, and each head's code as its own mixing coefficients. Heads are not forced to share a representation; they share a vocabulary. What they cannot do is invent a square-pair pattern outside the span of those 64 or 128 atoms, and that low-rank constraint is the point: geometry is the same at every layer (a diagonal is a diagonal in layer 1 and layer 8), so one dictionary is enough, it costs 262K parameters instead of 2.1M in the 5M model, and it receives gradient from all eight layers at once, which is the "accelerate learning" in the paper.

**How the bias can see the position.** The generator (my word for the small per-layer network that produces the bias: the projections and norms listed above, which take the layer's 64 input tokens and emit one code vector per head; the shared matrix then expands each code into a 64 × 64 bias; Lc0 calls the whole thing smolgen, "small generator") reads the whole board. In the 23M and 79M it projects each square token to 32 numbers and flattens the 64 × 32 in square order, so the code can depend on *where* things are, a locked pawn chain on d4/e5 included; from that it can emit coefficients that, say, down-weight the long-diagonal atoms (an atom, in the dictionary-learning sense, is one column of the shared matrix: 4,096 learned weights that form one fixed 64 × 64 table of bias values over (from-square, to-square) pairs; neither a square nor a coefficient, but a basis pattern that the coefficients scale) and up-weight knight-hop atoms, which is what "knowing the structure is closed" amounts to for attention. The 5M mean-pools over squares first, so its generator sees only a bag of features (material, pawn count and the like), enough for open-versus-closed in the coarse sense but not for where the chain sits; the paper prices that at about 0.2 points. The authors' correlation analysis says the result is mostly a position-independent geometric prior (bias rows agree 0.77 across positions) with a small position-specific modulation, while the dot-product term carries the semantics of this position. The case for a chess-specific encoding is then not that GAB understands pawn structure, but that piece movement is defined on square pairs (files, ranks, diagonals, knight hops), so parameterising the attention pattern directly over pairs is a better prior than giving each square a fixed vector and hoping q·k rediscovers the geometry; the 5M ablation prices that prior at 0.7–0.8 points over absolute or relative positional embeddings, and 83 Elo on the engine side.

Shapes, to remove the ambiguity. The shared weight W has shape 4,096 × 64 (rows are square pairs, columns are atoms). "Column" above refers to W, not to a board: column a of W has 4,096 entries, and reshaping those gives one complete 64 × 64 table, all from-squares by all to-squares. That table is atom a. There is not one atom per head: every head in every layer uses all 64 atoms and differs from the others only in its 64 coefficients (that the 5M model has 64 atoms and 8 × 8 = 64 heads is an unrelated coincidence; the 79M has 128 atoms and 256 heads). So an atom has the same shape as the bias a head adds to its dot product, but it is not that bias: a head's bias is the weighted sum of all 64 atoms, with the head's 64-number code as the weights.

```latex
A_a = \mathrm{reshape}(W_{:,a}, 64 \times 64), \qquad B^{(l,h)} = \sum_{a=1}^{64} c^{(l,h)}_a \, A_a, \qquad \text{logits}^{(l,h)}_{ij} = \frac{q_i \cdot k_j}{\sqrt{32}} + B^{(l,h)}_{ij}
```

The atoms A\_a are fixed after training and shared by every head in every layer; the code c changes per layer, per head and per position.

**Dot product versus bias: who does what.** Inside one head the attention logit for the pair (i, j) is q\_i·k\_j / √d\_head + GAB\_ij; the softmax over j turns that row into weights, the weights mix the *value* vectors v\_j of the other squares into square i, and the MLP then processes each square's vector on its own (per square, not per move; moves do not exist until the output head). Both terms are 64 × 64 per head and both are cheap at N = 64 (the dot product is 64 × 64 × 32 multiply-adds per head, a rounding error next to the MLP), so the question is not cost but what each can express. The bias is low-rank and coarse: a mixture of 64 or 128 fixed pair patterns, chosen from a bottlenecked summary of the board, so it cannot say "square i holds my queen and square j holds their king". The dot product can: q\_i is computed from square i's own vector, k\_j from square j's, and their product scores arbitrary learned feature matches between what is on the two squares. That is the division of labour the paper's correlation analysis reports: the bias is nearly the same across positions and varies little within one (geometry), the dot product varies with the position (semantics). "Hoping q·k rediscovers the geometry" describes the alternative: with ordinary positional embeddings, "same diagonal" has to be learned indirectly, by every head in every layer, as a dot product between the positional parts of two square vectors, mixed in with their content; GAB writes it down once as a separate term. The paper ablates the bias (worth 0.7–0.8 points over positional embeddings at 5M) but not the dot product; attention with the bias alone would be a fixed, content-blind mixing of squares, closer to a convolution than to attention.

**The shared matrix is the geometry, not a normaliser.** Scale is handled before it, by the LayerNorm on the code. The shared map is a 4,096 × d3 matrix, and each of its d3 columns is a complete 64 × 64 pattern over (from-square, to-square) pairs. It is the only place in the whole GAB path where a square index exists: the per-layer generator emits 64 or 128 plain numbers with no notion of squares, and this matrix turns them into something shaped like the board. So the dictionary holds the atoms (plausibly "same diagonal", "same file", "a knight's move apart", "distance falloff", each as a signed 64 × 64 table), and a head's code is its recipe for mixing them. The dictionary does not need to know why a head wants a diagonal, in the same way a palette does not know why a painter wants blue; it only needs to contain the colours that many heads across many layers keep asking for, and because it is trained jointly against all of them, those are exactly the patterns it learns. In the Lc0 lineage this component is called smolgen (the checkpoint keys still carry that name), and it is Monroe's contribution to Lc0's transformer nets.

**What individual heads do.** The paper does not publish a head-by-head catalogue. What it reports: the bias matrices look like piece-movement masks; the geometric heads shift from piece-movement patterns early in the game to king-movement patterns late; a cross-layer transcoder in layers 3–4 finds square-localised features for forks and pins. Whether specific heads specialise by piece or move type is plausible and unmeasured. It is an evening's experiment with the released 5M checkpoint and worth doing before Track G, because it tells you which inductive bias you are reproducing:

```python
# sketch; run `maia3-5m` once so the checkpoint lands in the cache, then:
import torch, matplotlib.pyplot as plt
from maia3.uci import parse_args, load_model
args = parse_args(["--model", "maia3-5m"]); args.checkpoint_path = "<path the engine printed>"
model = load_model(args)

# 1) the atoms: one 64x64 pattern per column of the shared matrix
D = model.gab_shared_weight.detach().cpu()              # (4096, 64)
atoms = D.T.reshape(64, 64, 64)                           # (atom, from, to)
e4 = 28
fig, ax = plt.subplots(8, 8, figsize=(12, 12))
for a in range(64):
    ax[a // 8][a % 8].imshow(atoms[a, e4].reshape(8, 8).flip(0), cmap="RdBu"); ax[a // 8][a % 8].axis("off")
fig.savefig("gab_atoms_from_e4.png")                      # what the dictionary contains

# 2) per head, in one position: hook every layer's bias generator
biases = []
for blk in model.transformer.layers:
    blk.self_attn.register_forward_hook(lambda m, i, o: biases.append(m._sq_bias(i[0]).detach()))
# build tokens for a position as the UCI engine does (tokenize_board + get_historical_tokens), run model(tokens, elo, elo),
# then biases[layer][0, head, e4] is that head's 64-vector of attention bias from e4: plot as 8x8 per (layer, head).
```

The atoms answer "what geometry does the model have words for"; the per-head plots in a few positions (open, closed, endgame) answer "which heads use which words, and does that change with the position".

Why it works, in the authors' analysis: the bias rows correlate 0.77 across different positions but only 0.005 within a position, while the dot-product part correlates 0.82 within a position; the bias carries geometry (files, ranks, diagonals, knight hops), the dot product carries the semantics of this position. Ablation at the 5M scale: learned absolute positions 54.7%, relative positions 54.6%, GAB 55.4%. At 3M, GAB matches a 4.6M absolute-position model with 35% fewer parameters and 39% fewer FLOPs. On the playing-strength side it was worth 83 Elo.

**Policy head.** Two linear projections of the encoder output give a query vector per source square and a key vector per destination square; a scaled dot product yields a 64 × 64 logit matrix, one entry per (from, to) pair. Promotions get an additive bias per promotion piece (knight, bishop, rook, queen), computed by a linear projection of the last-rank key vectors and applied to logits from the penultimate rank into the last rank. Castling is encoded as the king moving two squares; en passant as the pawn's diagonal move. Illegal entries are masked using the rules engine; the softmax runs over the survivors. This is why Maia-3 has no fixed move vocabulary (compare Lc0's 1,858 and Allie's 1,968): the head's output space is the squares themselves.

**Promotions, spelled out** (from models.py). A (from, to) pair under-determines a promotion: e7–e8 could be e7e8=Q, =R, =B or =N, and the 64 × 64 grid has one entry for it. The fix is 256 extra logits: for each of the 8 source files on the seventh rank and 8 target files on the eighth rank (64 pairs, mirrored so this covers Black too), four more numbers, one per promotion piece. Each is the ordinary pair score plus a number that depends only on the destination square:

```latex
\text{logit}(e7e8{=}N) = \text{score}(e7, e8) + b_N(e8), \qquad b(\cdot) = W_{\text{promo}} \, k_{\text{to}} \cdot \sqrt{d}
```

where k\_to is the destination square's key vector (the same one used in the dot product) and W\_promo is a 4-row linear map, so the destination square's representation decides how much to favour queen over knight here. "Additive bias" just means a term added to a logit rather than multiplied into it; the geometric attention bias is additive in the same sense. All of this lives in the output head, after the last encoder block: the eight blocks are plain attention-plus-MLP layers that know nothing about moves, and the pair scores, the promotion logits, the value and the time prediction are all read off the final 64 token vectors by separate small heads. The full policy output is therefore 4,096 + 256 = 4,352 logits. The legality mask then does the bookkeeping: when a pawn stands on the seventh rank the bare e7e8 entry is illegal (a pawn must promote) and is masked out while the four promotion entries survive; in every other position the 256 promotion entries are masked. Underpromotion probability comes out naturally: the four entries share one base score and differ only in b, so the model can give =N 1% and =Q 99% in most positions and reverse it where a knight promotes with check.

**The policy head, step by step, and why it is a dot product.** After the last block each square i holds a vector x\_i of width d (256 in the 5M). The head does three things:

1. Two projections, no activation: f\_i = W\_from x\_i and t\_i = W\_to x\_i, so every square gets a "from" vector and a "to" vector (64 of each, d numbers each). These are vectors, not logits.
2. A dot product for every ordered pair: logit(i → j) = f\_i · t\_j / √d. That is 64 × 64 = 4,096 numbers, an outer product of the two sets of vectors; there are no weights in this step. Which side is "from" is fixed by the training labels (the human move e2e4 is the target at index (e2, e4)), so W\_from learns what an origin looks like and W\_to what a destination looks like, and the matrix is not symmetric. For the 64 seventh-to-eighth-rank pairs, 256 promotion entries are added: logit(i → j) + W\_promo t\_j, one per piece.
3. Mask the entries that are not legal moves to −∞ and take one softmax over all 4,352. Not a softmax per row as in attention.

The whole head therefore owns three weight matrices: W\_from and W\_to (d × d each) and W\_promo (4 × d), about 131K parameters in the 5M model.

The alternative is a flat classifier: concatenate the 64 square vectors (64 × 256 = 16,384 numbers) and learn a linear map to 4,352 move logits. Three things are wrong with it. Size: 16,384 × 4,352 is 71M parameters, fourteen times the rest of the 5M model (285M for the 79M); the dot-product head is 500 times smaller and its compute is a million multiply-adds, a rounding error. Sharing: in the flat head every move has its own output weights, so what the model learns about e2→e4 teaches it nothing about d2→d4 or e3→e5; in the dot-product head one function judges every origin and one judges every destination, and all 4,096 moves share them, which is the same reason attention scores pairs with q · k rather than a learned 64 × 64 table. Structure: a move *is* an origin and a destination, and the bilinear form makes the logit a compatibility between the two squares as the encoder has come to see them ("my rook here" against "open file, undefended, there"); the flat head would have to rediscover that from data. It is not a restriction on what can be expressed: a 64 × 64 matrix has rank at most 64, and with d ≥ 64 any such matrix equals F Tᵀ for some choice of the from and to vectors, so the bilinear head can emit any move distribution the flat head can; the restriction is on parameters and on where the information has to live. Two moves from one square, e2→e3 against e2→e4, share f\_e2, and their comparison is f\_e2 · (t\_e4 − t\_e3): the origin vector weights the dimensions in which the destinations differ, which is the same shape as an ordinary softmax classifier, where one input vector is shared by every class and only the class weights differ, except that here the class weights t\_j are computed from the position rather than stored. What the dot product gives up is that logit(i → j) depends only on x\_i and x\_j, so any context that matters for the move has to be in those two vectors already; the eight attention layers exist to put it there. Lc0 switched from a convolutional policy head to this attention-style head in 2022 and gained strength; Maia-1 and Maia-2 used a fixed 1,858-move vocabulary with per-move output weights, the middle option, which is what Maia-3's 57.1% against Maia-2's 52.0% also retires.

**Value head.** Mean-pool the 64 encoder outputs, LayerNorm, linear to a hidden layer as wide as the model (d, not 128; corrected from the code), ReLU, linear to three logits (ordered loss, draw, win in the code), trained with weight 0.1 against the game result. It predicts how games between players like these tend to end, which is a human-outcome prior, not an evaluation.

**Third head: time.** The released model also carries a "ponder" head, the same mean-pool → LayerNorm → linear → ReLU → linear shape ending in one number, which predicts how long the player thinks before this move (the data pipeline attaches the move's clock time as a label, scaled by 1/100). The UCI engine ignores it, the paper does not headline it, and the data pipeline can also feed base time, increment and clock remaining as per-square channels (include\_time\_info), which is off in every released config. For a narrator this is a free signal that the model family already has an Allie-style time-use prediction waiting to be used.

**What is deliberately absent.** No search, no recurrence, no explicit legality, no explicit rules; and the only chess-specific inductive biases are the square-token layout, the geometric bias, and the from–to head.

## Model sizes and where the parameters live

Four released sizes, all 8 layers, differing only in width; accuracy rises slowly with size, which is why the 5M is the right model to iterate on and the 79M the one to report.

| Model | Width d | Heads | Params | Accuracy (Allie set) | Where to run it |
| --- | --- | --- | --- | --- | --- |
| Maia-3-3M (ablation) | 192 | 6 | \~3M | 54.8% | Laptop CPU |
| Maia-3-5M | 256 | 8 | \~5M | 55.4% | Laptop CPU, milliseconds per position |
| Maia-3-23M | 512 | 16 | \~23M | 56.6% | CPU fine; GPU for bulk feature extraction |
| Maia-3-79M | 1024 | 32 | \~79M | 57.1% | CPU still fine for single positions; GPU for batches |

Parameter accounting for one layer of width d: attention projections 4d², MLP with expansion 2 is 4d², so roughly 8d² per layer and 64d² for eight layers. At d = 1024 that is about 67M, and the rest of the 79M is the input lift (352 × 1024), the GAB network, the policy and value heads and the norms. At d = 256 the same arithmetic gives about 4.2M in the layers, which is the 5M model. Doubling width quadruples parameters, and each doubling bought 1.2 then 0.5 points of accuracy, so the curve is flattening by 79M; the authors attribute the ceiling to human inconsistency, not model capacity.

## Training data

The data is the public Lichess database, filtered to blitz and rebalanced so that every rating level counts equally. Nothing proprietary is involved, which is what makes a reproduction possible.

| Aspect | Maia-3 |
| --- | --- |
| Source | [Lichess open database](https://database.lichess.org/): monthly PGN dumps of all rated games, with clock times |
| Period | January 2023 to July 2025 |
| Time control | Blitz only (Lichess's blitz band, roughly 3 to 8 minutes per game); blitz ratings are the most comparable across players |
| Rating binning | Each game is assigned by the *average* of the two players' ratings to one of 22 bins: 20 bins of 100 points from 600 to 2,600, one below 600, one above 2,600 |
| Resampling | Games are read in chunks of 20,000; each chunk contributes games to each bin until the bin holds 10, or the chunk runs out. The effect is a training set where a 2,500 game is as common as a 1,500 game, unlike the raw data where the middle dominates |
| Positions per game | 32 sampled at random, or all if the game has fewer; keeps games from contributing hundreds of correlated positions |
| Filtering | The first 10 moves are *kept* (unlike Maia-2, which dropped them); any move made with under 30 seconds on the clock is dropped, since time-pressure moves are not representative |
| Per-position record | FEN of the position, the seven previous FENs, both ratings, the move played, the game result |
| Total size | Not stated in the paper; 32 positions per game across 31 months of rebalanced blitz implies hundreds of millions of positions |

Two held-out sets, both from Lichess blitz: the **Allie test set** (884,049 positions from 2022 games, first 10 moves and time-pressure moves removed), used for every comparison so that Maia-2, Allie and GPT-3.5 are scored on the same positions; and **Allie-augmented** (1,087,778 positions), which adds August and September 2025 games capped at 1,000 per bucket to cover the very low and very high ratings the 2022 set lacks. The test year (2022) predates the training period (2023–2025), which avoids leakage by time and means the model is tested on slightly older play.

For a reproduction, the pipeline is: download monthly `.pgn.zst` files, keep rated blitz games with clock annotations, assign the bin, resample per chunk, sample 32 positions per game, and write (history, ratings, move, result) records. The Maia-2 repository's `fetch_data.sh` and its filtering flags cover the first two steps; the rest is a few hundred lines of python-chess.

## Training recipe

A conventional supervised run; the paper's Table 4 gives enough to reproduce it, and the compute is within reach of a rented GPU for the small sizes.

| Setting | Value |
| --- | --- |
| Optimizer | AdamW |
| Batch | 128 positions, with 4 steps of gradient accumulation (effective 512) |
| Steps | 1,000,000 |
| Learning rate | Peak 5 × 10⁻⁵, floor 1 × 10⁻⁵; 1,000 warmup steps; cosine cycles of 50,000 steps that restart ("cyclic cosine annealed with refresh") |
| Weight decay | 1 × 10⁻⁶ |
| Gradient clipping | Norm 3.5 |
| Precision | Mixed precision (AMP), initial loss scale 256 |
| Loss | Policy cross-entropy plus 0.1 × value cross-entropy |
| History masking | With probability 5%, a uniformly random amount of the 7-ply history is blanked |
| Hardware, 23M | 8 × A100, a few days |
| Hardware, 79M | 8 × A100, about a week |
| Hardware, smaller runs | 2 × A100, about a week |

What 1M steps means: 512 positions per step is 512M position-visits, so each position in a corpus of a few hundred million is seen a handful of times. Data loading dominates for a model this small; the GPU is mostly waiting unless positions are pre-tensorized and sharded.

What the paper leaves unstated, and the released code or an email must settle: whether the policy loss is computed over legal moves only (masked) or over all 4,096 pairs with the played move as target; pre- versus post-norm; dropout; whether the 5% history mask blanks whole plies or random slots; the train/validation split; and the exact Elo used for a player (the rating before the game, presumably from the PGN header). None of these change the design, but a reproduction that gets one wrong will land a point or two short and not know why.

For comparison, the playing-strength sibling (Leela-CF, 191M) used Nadam, 6M steps, a step schedule from 2 × 10⁻³ and stochastic weight averaging on self-play data; the ablations there ran 1.4M steps on one A100 at batch 2,048 in about four days. That last number is the best guide to hobby-scale cost: a small Chessformer on one A100 for a few days is enough to see the architecture's effects.

## Evaluation and results

The metric is top-1 move-matching accuracy on the Allie test set, with every competitor scored on the same positions. Maia-3-79M sets the searchless state of the art and the 5M is within 1.7 points of it.

| Model | Accuracy | Params | Uses history | Uses search |
| --- | --- | --- | --- | --- |
| Maia-3-79M | 57.1 ± 0.1% | 79M | yes | no |
| Maia-3-23M | 56.6 ± 0.1% | 23M | yes | no |
| Allie, adaptive search | 55.9 ± 0.1% | 355M | yes | yes |
| Allie, policy only | 55.7 ± 0.1% | 355M | yes | no |
| Maia-3-5M | 55.4 ± 0.1% | 5M | yes | no |
| GPT-3.5, fine-tuned on game sequences | 53.7 ± 0.1% | 175B | yes | no |
| Maia-2 | 52.0 ± 0.1% | 23M | no | no |
| Maia-1 family (best bin per position) | 51.6 ± 0.1% | 92M total | no | no |

Readings. A 5M Chessformer beats a 355M sequence model, so the square-token design plus the geometric bias is worth more than 70× the parameters spent on learning the board from move strings. Maia-2's 53.3% on its own test set becomes 52.0% here, a reminder that test sets differ and only same-set comparisons count. The gain over Maia-2 is 1.2 points overall but up to 5 points for very strong players (Figure 5 and 6 of the paper break it down by the mover's and the opponent's rating); at low and intermediate ratings accuracy sits near 50% for every model, which the authors read as a ceiling set by human inconsistency rather than by the models.

Ablations, all at the 5M scale unless noted:

| Ablation | Result |
| --- | --- |
| History length | 0 plies 54.0%, 7 plies 55.4%, 31 plies 55.4%: history is worth 1.4 points and saturates fast |
| Positional encoding | Learned absolute 54.7%, relative 54.6%, GAB 55.4% |
| GAB at 3M | 54.8%, matching a 4.6M absolute-position model with 35% fewer parameters and 39% fewer FLOPs |
| Pooling in GAB (5M) | About 0.2 points cheaper than the full projection |
| History masking in training | Costs under 0.05 points and makes bare-position inference work |
| Value head | Win/draw/loss accuracy about 62.6–62.8% at every size; the value head is a bystander |

Perplexity by rating is reported in a figure but not as a table; top-k accuracy is not reported at all, which matters for the narrator use case (the whole distribution) and is worth measuring in a reproduction. Interpretability: a cross-layer transcoder on layers 3–4 finds square-localized features for forks, pins and similar motifs, and the geometric bias heads visibly shift from piece movement early in the game to king movement late; the authors call these results preliminary.

## What is released, and what is not

Weights, the architecture and an inference wrapper are public; the training loop, the data pipeline and a Python API for the full policy are not. The paper says "we open-source all code and data" at the repo, so the gap reads as lag rather than intent.

| Item | Status | Where |
| --- | --- | --- |
| Weights, four sizes | Released | Hugging Face: `UofTCSSLab/Maia3-5M`, `-23M`, `-79M`, `Maia3-ablate-3M`; downloaded and cached on first run |
| Architecture code | Released inside the pip package (the presets "apply the correct architecture settings"; custom flags such as `--dim-vit`, `--num-heads`, `--gab-gen-size` expose it) | [github.com/CSSLab/maia3](https://github.com/CSSLab/maia3), package `maia3` |
| Inference | Released as a UCI engine: `maia3-5m`, `maia3-23m`, `maia3-79m`, `maia3-uci` | Same repo |
| UCI options | `Elo` (both sides), `SelfElo`, `OppoElo`, `Temperature` (0 = argmax), `TopP`, `MultiPV` (number of likely human moves reported) | Same |
| Output | MultiPV `info` lines with a WDL from the value head (a human-outcome prediction, not an evaluation) and a compatibility centipawn number; then `bestmove` | Same |
| Python API for the full policy | Not documented; MultiPV is the only described route to several candidates | Gap |
| Training loop | Not released | Gap (track G) |
| Data pipeline | Not released for Maia-3; Maia-2's `fetch_data.sh` and filters are the closest public code | Gap |
| Fine-tuning | Not released | Gap |
| Paper | ICLR 2026, arXiv 2605.19091; authors Monroe, Eilender, Chalmers, Tang, Anderson | [arXiv](https://arxiv.org/abs/2605.19091) |
| License | AGPL-3.0 for the repository; the weights carry no separate license statement on the repo page | Copyleft: a service built on it must publish its source |

The AGPL matters for one thing only: if Maia-3 ends up inside a hosted narrator, that narrator's code must be open too. For a research repo that is the plan anyway.

## Using it

Ten minutes from install to a human move distribution on a laptop.

```bash
git clone https://github.com/CSSLab/maia3.git && cd maia3
python -m pip install .
maia3-cache                 # pre-downloads the 5M weights
maia3-5m                    # starts a UCI engine on stdin/stdout
```

From Python through python-chess, the engine is driven like any UCI engine; `nodes=1` means one forward pass, since there is no search:

```python
import chess, chess.engine

eng = chess.engine.SimpleEngine.popen_uci([
    "maia3-uci", "--model", "maia3-5m", "--use-uci-history", "--elo", "1500",
])
board = chess.Board("2kr3r/ppB1bp1p/5q2/n2P4/8/2P3Q1/PP3PPP/R4RK1 b - - 0 1")

# several likely human moves at one rating, via MultiPV
eng.configure({"SelfElo": 1000, "OppoElo": 1000, "MultiPV": 5})
info = eng.analyse(board, chess.engine.Limit(nodes=1), multipv=5)
for line in info:
    print(line["pv"][0], line.get("wdl"))

# a findability curve: the same position at a ladder of ratings
for elo in range(1100, 2300, 200):
    eng.configure({"SelfElo": elo, "OppoElo": elo})
    best = eng.play(board, chess.engine.Limit(nodes=1)).move
    print(elo, best)
eng.close()
```

Three practical notes. First, `--use-uci-history` matters: without the move list the model sees a bare position and its seven history slots are filled with copies, which is the 54.0% regime rather than 55.4%; feed the game from the start whenever you have it. Second, MultiPV returns candidates and WDL but not the probability of each move; to get P(move) for every legal move (which the narrator and the salience features need) you load the model in Python directly, run the forward pass and read the masked softmax over the 64 × 64 grid, a short function once the package's model class is located. Third, Temperature 0 gives the argmax for play; for sampling human-like games (practical-chances rollouts) set Temperature 1 and TopP 1.

On the fixture position above (the one from the Maia Platform screenshot in the narrator doc: Maia-2 at 1000 gave Rde8 36%, Rdg8 27%, Rhg8 24%), the first thing to check with Maia-3 is whether the three-way split and the Rhg8-rises-with-rating shape reproduce; they should, within a few points, and the ladder loop above is the test.

## What it would take: the training and fine-tuning loop (track G)

About three weeks for one person with a rented GPU: one week of data plumbing, one of the loop and a short validation run, one of fine-tuning support and write-up. The model is fully specified; the work is engineering, and the deliverable is validated by reproducing the 5M number.

| Component | Build | Effort | Notes |
| --- | --- | --- | --- |
| Model | Import the architecture from the `maia3` package; if its model class is awkward to train through (inference-only code paths, no dropout flags), re-implement from the paper: input lift, 8 encoder layers with the GAB bias network, policy head with promotion bias, value head | 2–4 days | A few hundred lines; load the released state dict into the re-implementation and check that policies match to float precision, which proves the port |
| Tensorizer | PGN → per-position records: the 8 boards as 64 × 96 piece bits (flipped to the mover), the two ratings, the played move as a (from, to, promotion) index, the result; history padding by repetition | 3–4 days | python-chess; this is the part everything else depends on, and it doubles as the input code for F |
| Data pipeline | Monthly Lichess dumps → rated blitz with clocks → 22-bin resampling in chunks of 20,000 → 32 positions per game → drop under-30-second moves → sharded tensor files | 3–4 days | Start from Maia-2's `fetch_data.sh` and filters; one month of Lichess (tens of millions of games) is more than enough for a validation run |
| Loss and masking | Cross-entropy over the 64 × 64 logits, illegal pairs masked to −∞ (the sensible reading; confirm against the code), promotion handling, 0.1 × WDL loss; 5% random history masking | 1 day | Legal-move masks come from python-chess per position and can be precomputed into the shards |
| Training loop | AdamW, warmup 1,000, cosine cycles of 50,000 with restarts, clip 3.5, AMP, effective batch 512, checkpointing, resume | 2 days | PyTorch; no distributed training needed below 23M |
| Evaluation | Top-1 accuracy on the Allie test set (reconstructible: 2022 Lichess blitz, first 10 moves and under-30s moves removed), plus top-k and perplexity, which the paper does not report | 2 days | Same-set comparison against the released weights is the acceptance test |
| Fine-tuning mode | Resume from released weights with a lower learning rate on a narrower corpus: one rating band, one time control, one player, one era | 1–2 days | The mode F needs; also the mode that gives the narrator a rapid-tuned or classical-tuned prior |

Compute plan. Validation: the 5M model on one A100 (or a 24 GB consumer card) for one to two days at a reduced step count, targeting within a point of 55.4%; the paper's own small runs took a week on two A100s for the full 1M steps. Full reproduction of the 23M: 8 A100s for a few days, which is a cloud bill in the low hundreds of dollars, optional. Pre-tensorize and shard the data so the GPU is not starved; at 5M parameters the forward and backward passes are cheap and the loader is the bottleneck.

Validation plan, in order: (1) the ported model reproduces the released policy on 1,000 positions; (2) the tensorizer round-trips a PGN to boards and back; (3) a short run from the released weights at a tiny learning rate does not move accuracy, which proves the loss and masks are right; (4) a run from scratch on one month of data climbs past 50% within hours; (5) the reduced-step 5M run lands within a point of 55.4%.

Risks. The policy-loss convention (masked or not) and the exact history-mask semantics are unstated and must be checked against the code or the authors; the Lichess rating used for a player (pre-game, from the PGN header) must match theirs; and the Allie test set must be rebuilt by hand, so document the filters. None of these is hard; all of them can quietly cost a point.

## What it would take: Maia4All on Maia-3 (track F)

[Maia4All](https://arxiv.org/abs/2507.21488) (Tang et al., 2025) turned Maia-2 into a model of an individual player from 20 games by replacing the rating embedding with a per-player one. On Maia-3 the same idea is simpler, because the rating is already a vector that every square token carries.

The recipe, in three steps:

1. **Enrichment.** Pick prototype players: the 100 most active Lichess accounts in each of 11 rating bins, 1,100 in all. Give each a free 128-dim embedding in place of the mover's soft Elo vector, initialized at that player's rating point on the weak–strong line, and fine-tune the whole network plus the 1,100 embeddings on their 2023 games. This teaches the network to read off-line vectors as players rather than ratings. The paper ran about 200k steps at batch 8,192 on Maia-2; on Maia-3-5M it is days on one GPU, and it needs track G's loop.
2. **Prototype matching.** Train a small transformer (a few layers, mean-pooled) over a player's (before, after) position features from the frozen trunk to classify which prototype they most resemble; the paper reports 89% top-1 among 1,100 from 800 positions. Cheap.
3. **Democratization.** For a new player, initialize their embedding as the softmax-weighted average of the top-k matched prototypes' embeddings (k is unstated; the paper's text case study used 2), freeze the network, and fit only that one 128-dim vector on the player's 20 games (800 positions). Minutes on a laptop. Result in the paper: 53.2% vs 51.5% for Maia-2 at 800 positions; 53.8% vs 51.5% with more data.

| Variant | What it needs | Effort | What you learn |
| --- | --- | --- | --- |
| Embedding-only (no enrichment) | The tensorizer, a forward pass through the released weights with gradients flowing to one input vector | 1–2 weeks, no training loop, CPU for the 5M | Whether a frozen Maia-3 can read an off-line rating vector as a player at all; the paper's Table 3 and 4 say frozen works at low data on Maia-2, but Maia-3's line-interpolated embedding is a different space |
| With prototypes | Plus the matcher (cheap) and a prototype pool with embeddings fit the same way | +1 week | The +0.8 points that prototype initialization added over rating initialization |
| Faithful (with enrichment) | Plus track G's loop for the enrichment fine-tune | +2 weeks and a GPU | The full reproduction, and a published-grade comparison |

Experiments that make it a result rather than a port: (a) frozen vs enriched on Maia-3, which the Maia4All paper could only test on Maia-2; (b) how the gain scales with games per player at 5, 20, 100; (c) whether per-player embeddings learned at blitz transfer to that player's rapid games; (d) whether the embedding moves along the weak–strong line as a player improves over a year, which would make it a progress tracker. Deliverable: `player_prior(fen, history, lichess_username)` and a table of these numbers. Risks: the gain to detect is one to two points, so evaluation needs thousands of held-out positions per player and careful per-player splits by date; an off-line vector may be read poorly by a frozen network (fallback: LoRA adapters on the attention layers, which again needs G); and prototypes drawn from 2023 may drift from 2025 play.

## Open questions

To ask the authors (Daniel Monroe, Ashton Anderson, Zhenwei Tang at CSSLab) before building, since each is a day of guessing otherwise:

- [ ] Is a training-code release scheduled? The paper says all code and data are open-sourced; the repo is inference-only.
- [ ] Is the policy loss computed over legal moves only, or over all 4,352 logits (4,096 pairs plus 256 promotion entries)? The inference package ships get\_legal\_moves\_mask in dataset.py, which suggests the training pipeline masks too, but only the training code can confirm it.
- [x] Pre-norm or post-norm, and any dropout? Settled from the released code: post-norm, RMSNorm in the blocks, LayerNorm after the stack, no QKV biases, dropout 0 in the inference configs (training-time dropout unknown).
- [ ] What exactly does the 5% history mask blank: whole trailing plies, or random slots?
- [ ] Which rating is used per player: the pre-game rating from the PGN header?
- [ ] Is the Allie test set available as a file, or must it be rebuilt from 2022 Lichess blitz with the stated filters?
- [ ] Is a Maia4All port to Maia-3 in progress? The vector-shaped rating slot keeps that door open and the Maia4All first author is on the Maia-3 paper, but the paper announces nothing and the inference code exposes only Elo options; the answer decides whether track F duplicates work in flight.

To settle by experiment:

- [ ] Does Maia-3-5M reproduce the fixture position's three-way split (Rde8 / Rdg8 / Rhg8) and the Rhg8-rises-with-rating shape from the Maia Platform?
- [ ] Top-k accuracy and calibration of the full distribution at each size, which the paper omits and the narrator depends on.
- [ ] Does a frozen Maia-3 read a per-player vector off the weak–strong line as a player?
- [ ] How much does bare-position inference (no history) hurt on rapid and classical games, which the blitz-trained model never saw?

## Sources

Read in full for this doc:

- [Chessformer: A Unified Architecture for Chess Modeling (arXiv 2605.19091, ICLR 2026)](https://arxiv.org/pdf/2605.19091), the Maia-3 paper
- [CSSLab/maia3 repository](https://github.com/CSSLab/maia3), inference code, presets, UCI options
- [Learning to Imitate with Less: Maia4All (arXiv 2507.21488)](https://arxiv.org/pdf/2507.21488)

For the lineage and comparisons:

- [Maia-2: A Unified Model for Human-AI Alignment in Chess (NeurIPS 2024)](https://arxiv.org/pdf/2409.20553) and the [maia2 repository](https://github.com/CSSLab/maia2), which has the training code and Lichess fetch script
- [Aligning Superhuman AI with Human Behavior: Chess as a Model System (KDD 2020)](https://arxiv.org/pdf/2006.01855v3), the original Maia
- [Human-Aligned Chess With a Bit of Search (Allie)](https://arxiv.org/pdf/2410.03893) and the [Allie 2.0 repository](https://github.com/y0mingzhang/allie)
- [Maia-3 weights on Hugging Face](https://huggingface.co/collections/MaiaChess/maia3)
