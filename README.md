# Build the best nonogram solver, 2 December 2026

[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/DropsterMind/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/DropsterMind/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Deterministic nonogram solver in one Node 22 program (`main.ts`). Small
puzzles: exact line DP propagation, failed-literal probing, and
depth-first search. Large puzzles: cavity belief propagation over the
row/column line factors, confident-cell fixing, exact search on the
remainder, and a min-conflicts repair fallback. Work is budgeted by
iteration/node/step counts, never by the clock, so repeated runs write
identical bytes and finish well inside the 60 second wall. Practice
set: 9 of 10 solved in about 6 seconds.

Entry for the make.fun bounty
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202).
MIT licensed.
