"""Mechanistic interpretability on Maia-3: the shared code of the concept notebooks
(notebooks/concepts/).

Each notebook writes out the idea it teaches in its own cells. What lives here is what a
later notebook needs from an earlier one, and the plumbing that would be the same in all:

  positions     the test positions: the royal fork (FORK), nine more knight forks (FORKS) and two
                positions from real games with their history (DANGEROUS_TRADE, UNCOVERED_ROOK), two mate puzzles
                (OPENED_FILE, VACATED_SQUARE)
  engine        a chessformer_lens MaiaEngine whose input tokens carry the board's real history
  data          positions sampled from Lichess games, with their history and ratings
  core          activations at any hook point, batched policies with hooks, gradients
  concepts      chess facts per square: concepts to probe for, piece labels, checkable claims
  dictionaries  the SAE (notebook 4) and transcoder (notebook 5) classes, and per-layer training
  features      sparse feature activations, labels by concept matching, top examples
  graph         the frozen replacement model and attribution graph of notebook 6
  lines         Lichess puzzles, an exact search for short mates (and its stored results),
                the move probe, boards with a line drawn
  plots         boards with heat maps and with arrows between squares
"""

from .positions import DANGEROUS_TRADE, FORK, FORKS, OPENED_FILE, POSITIONS, UNCOVERED_ROOK, VACATED_SQUARE, Position
from .engine import history_boards, history_tokens, load_engine
from .data import board_of, load_positions, ratings_of, sample_positions
from .concepts import (CLAIMS, CONCEPTS, PIECES, POPULATION, auroc, claim_labels, concept_labels, fit_probes,
                       piece_labels, population_masks, square_claims, square_concepts)
from .core import (REPO, collect, forward_tokens, kl_div, legal_masks, lichess_positions, move_gradients,
                   policy_logprobs, sq_index, sq_name, tokens_for)
from .dictionaries import (SAE, Transcoder, cache_path, default_device, fit_sae, fit_transcoders, fvu, train_sae,
                           train_transcoder)
from .features import (LABEL_NAMES, ConceptMatch, FeatureActs, feature_acts, label_truth, match_concepts,
                       show_feature)
from .plots import board_grid, example_boards, flow_board, flow_gif, heat_board
from .graph import Contributions, Graph, ReplacementModel, attribution_graph, draw_graph
from .lines import (LABELS, MoveProbe, can_mate, depth_table, fit_move_probe, forces_mate, lichess_puzzles, line_board,
                    mate_depths, mate_depths_many, mating_moves, move_table, puzzle_line, shuffle_weights,
                    without_piece)
