# Running the paper experiment

From the project folder, in Git Bash:

| Command | What it does |
|---|---|
| `./run_paper.sh --setup` | once: installs the dependencies, runs the tests and a 2-minute pilot |
| `./run_paper.sh` | starts the experiment `experiments/paper_n4_8.json` in the background |
| `./run_paper.sh --log` | follows the progress (Ctrl+C stops following, not the run) |
| `./run_paper.sh --resume` | continues the latest experiment after a stop (restart, power loss, error) |
| `./run_paper.sh --retry-errors` | runs again the MILO runs with status `ERROR` (out of memory) |

- The run keeps going after you close the remote session.
- Run only one command that starts a run at a time: wait until the log says `experiment done`, or until the run
  has stopped, before `--resume` or `--retry-errors`.
- If the run stops with an error, its message is in the latest `console_<time>.txt` of the output folder.
- The summary (`summary.tex`, `summary.csv`, `violations.csv`) is written in the experiment folder after every
  layer (n = 4, 5; then 6; then 7; then 8).
- The details are in the README ("The paper experiment").
