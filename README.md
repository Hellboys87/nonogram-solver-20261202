# nonogram-solver-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Hellboys87/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Hellboys87/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Deterministic nonogram solver: line-DP propagation to a fixed point, then probing DFS with backtracking when line solving stalls. One run answers all 10 puzzles of a set in well under the 60-second wall budget, deterministically — two runs produce byte-identical output.

## How it works

- **Parse** `puzzle.txt`: width and height, then row clues top to bottom, then column clues left to right (`0` = empty clue).
- **Line solve (DP)**: for each row and column, a forward/backward dynamic program enumerates every placement consistent with the cells already known and fixes the cells that agree across all placements. Rows and columns iterate to a fixed point.
- **Search**: when propagation stalls, branch on the most constrained unknown cell, try both values with full propagation per branch, depth-first with backtracking. The work budget scales with puzzle size, never with the wall clock, so output is fully deterministic.

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Requires Node.js 22 (type-stripping; standard library only, no network). The program reads `/input/<id>/puzzle.txt` for `i001`–`i010` and writes `/output/<id>/solution.txt` — one line per row, `#` filled and `.` empty, exactly the puzzle's width. Two runs on the same set produce byte-identical output.

---

<sub>Entered on [make.fun](https://make.fun/?ref=9xcq3bkm&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
