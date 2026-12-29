#!/usr/bin/env bash
# The paper experiment (experiments/paper_n4_8.json) with one command. See RUN.md.
#
#   ./run_paper.sh                 start the experiment (in the background)
#   ./run_paper.sh --resume        continue the latest experiment folder (in the background)
#   ./run_paper.sh --retry-errors  run again the MILO runs with status ERROR (in the background)
#   ./run_paper.sh --setup         install the dependencies, run the tests and the pilot (in the foreground)
#   ./run_paper.sh --log           follow the progress of the latest experiment folder (Ctrl+C stops following only)
#
# The run is started outside the shell session (Windows Win32_Process.Create), so it keeps running when the
# remote session (SSH or Remote Desktop) is closed. Its console output goes to console_<time>.txt in the
# output root. Start only one run at a time.
set -euo pipefail
cd "$(dirname "$0")"

OUT_ROOT="${OUT_ROOT:-results}"          # folder under which the experiment folder is created
EXPERIMENT="${EXPERIMENT:-paper_n4_8}"   # experiments/<EXPERIMENT>.json
PYTHON="${PYTHON:-python}"

latest_folder() {
    ls -d "$OUT_ROOT"/*_"$EXPERIMENT" 2>/dev/null | sort | tail -n 1
}

start_detached() {
    # $@: the arguments of src/run_experiment.py
    mkdir -p "$OUT_ROOT"
    local console="$OUT_ROOT/console_$(date +%Y-%m-%d_%H-%M-%S).txt"
    local python_exe
    python_exe="$(cygpath -w "$(command -v "$PYTHON")")"
    local args="${*//\//\\}"
    local command_line="cmd /c \"\"$python_exe\" src\\run_experiment.py $args > ${console//\//\\} 2>&1\""
    local here
    here="$(cygpath -w "$(pwd)")"
    powershell.exe -NoProfile -Command "\$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = '$command_line'; CurrentDirectory = '$here'}; exit \$r.ReturnValue"
    echo "started in the background; console output: $console"
    echo "follow the progress with: ./run_paper.sh --log"
}

case "${1:-}" in
    "")
        start_detached "experiments/$EXPERIMENT.json" "$OUT_ROOT"
        ;;
    --resume)
        start_detached --resume "$(latest_folder)"
        ;;
    --retry-errors)
        start_detached --retry-errors "$(latest_folder)"
        ;;
    --setup)
        "$PYTHON" --version
        "$PYTHON" -m pip install -r requirements.txt
        "$PYTHON" -m pytest -q
        "$PYTHON" src/run_experiment.py experiments/pilot.json "$OUT_ROOT"
        ;;
    --log)
        sleep 2
        tail -n 20 -f "$(latest_folder)/run_log.txt"
        ;;
    *)
        echo "unknown option: $1 (see the top of run_paper.sh)"
        exit 1
        ;;
esac
