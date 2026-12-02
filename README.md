# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Dikac17/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Dikac17/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A deterministic nonogram solver in TypeScript (Node 22, stdlib only, no dependencies). It reads each puzzle's row and column clues, then searches row by row: every column is tracked as a small automaton over its clue, which counts (in log space) how many completions each cell value keeps alive; a suffix-best table over the row automaton orders placements best-first, and a beam search over row prefixes plus depth-first backtracking with a work-based budget find a grid satisfying every clue. Each solution is verified against all row and column clues before it is written. The search budget is counted in work (nodes and placement steps), never in wall-clock time, so two runs write byte-identical output. It answers all 10 puzzles in one run, well inside the 60-second limit.

## Run it

```sh
# Solve the practice set (from the kit) into ./out
MAKEFUN_INPUT_DIR=../kit/nonogram-solver-01-run-20261202-kit/practice/input \
MAKEFUN_OUTPUT_DIR=./out \
node main.ts
```

Each puzzle's answer lands in `<output>/<id>/solution.txt` (`#` filled, `.` empty, one line per grid row).

---

<sub>Entered on [make.fun](https://make.fun/?ref=1xzg4p72&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
