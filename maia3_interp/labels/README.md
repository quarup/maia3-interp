# Stored search results

Output of `maia3_interp.mate_depths_many` for the positions of concept notebook 12: for
every position that has one, the legal moves that force mate within 3 and in how many moves.
Positions without a forced mate are left out.

| File | Positions |
| --- | --- |
| `games_45000.json` | the first 45,000 of `lichess_positions` (rated blitz, July 2019) |
| `mateIn1_3000.json`, `mateIn2_5000.json`, `mateIn3_3000.json`, `crushing_5000.json` | the first puzzles of each theme from `lichess_puzzles` |

The exact search takes over an hour of CPU time for these 61,000 positions, which is why its
results are in git while the positions themselves (`data/`) are not. Each file carries a hash
of the positions it was computed for. If the positions a notebook asks about differ (for
example because the Lichess puzzle database has changed), the file is ignored and the search
runs again.
