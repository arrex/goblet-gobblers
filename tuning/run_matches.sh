#!/usr/bin/env bash
# tuning/run_matches.sh: run your agent against a list of opponents, one results file each.
#
# Usage (from anywhere):
#   bash tuning/run_matches.sh                                  # uses the AGENTS list below
#   bash tuning/run_matches.sh backtest/v1.py backtest/v2.py    # opponents from the command line
#   SEEDS=8 WORKERS=2 bash tuning/run_matches.sh                # override settings for one run
#   EXTRA_ARGS="--win_length 3" bash tuning/run_matches.sh      # extra compare.py options for every match
#   EXTRA_ARGS="--a_kw fixed_depth=2 --b_kw fixed_depth=2 --unlimited_time" bash tuning/run_matches.sh
#
# Each match is seat-swapped: games = 2 * SEEDS (48 seeds covers every board setup once).
# The live progress line shows in the terminal; the .txt files contain only the clean results.

# ------------------------------------------------------------------ settings
SEEDS="${SEEDS:-4}"                    # number of setups per match (games = 2 * SEEDS)
WORKERS="${WORKERS:-4}"                 # parallel games; keep <= physical cores - 1 (time-based search)
ME="${ME:-agents/student_agent.py}"     # your current agent
START="${START:-0}"                     # first seed; change it to test on a different set of boards
EXTRA_ARGS="${EXTRA_ARGS:-}"            # extra options passed to compare.py
GAME_LOGS="${GAME_LOGS:-1}"             # 1 = also write one move-by-move file per seed (both games); 0 = off

# Opponents (paths relative to the project root, or registry names like greedy_agent)
AGENTS=(
  "backtest/minimax_agent.py"
  "greedy_agent"
)
# ------------------------------------------------------------------

set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1       # project root

# command-line arguments replace the list above
if [ "$#" -gt 0 ]; then
  AGENTS=("$@")
fi

# pick the python of the virtual environment if there is one
if   [ -x ".venv/Scripts/python.exe" ]; then PY=".venv/Scripts/python.exe"   # Windows (Git Bash)
elif [ -x ".venv/bin/python" ];         then PY=".venv/bin/python"          # Linux / macOS / WSL
else PY="${PYTHON:-python}"; fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="results/run_${STAMP}"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.txt"

trap 'echo; echo "interrupted"; exit 130' INT

{
  echo "run $STAMP | me=$ME | seeds=$SEEDS (games per match: $((2 * SEEDS))) | workers=$WORKERS | start=$START"
  [ -n "$EXTRA_ARGS" ] && echo "extra args: $EXTRA_ARGS"
  echo "------------------------------------------------------------------------------------------"
} | tee "$SUMMARY"

T_ALL=$SECONDS
N=0
for OPP in "${AGENTS[@]}"; do
  N=$((N + 1))

  # a path that does not exist is skipped (registry names have no .py or slash, so they pass)
  case "$OPP" in
    *.py|*/*) if [ ! -f "$OPP" ]; then
                echo "[$N/${#AGENTS[@]}] SKIPPED $OPP (file not found)" | tee -a "$SUMMARY"
                continue
              fi ;;
  esac

  NAME="$(basename "$OPP" .py)"
  RAW="$OUT/.${N}_${NAME}.raw"
  RES="$OUT/${N}_${NAME}.txt"

  echo
  echo "[$N/${#AGENTS[@]}] $ME  vs  $OPP"
  T0=$SECONDS

  GDIR="$OUT/games_${N}_${NAME}"
  LOG_OPT=()
  [ "$GAME_LOGS" = "1" ] && LOG_OPT=(--game_logs "$GDIR")

  # tee shows the live progress bar in the terminal and keeps the raw output (with \r updates)
  # shellcheck disable=SC2086
  "$PY" -u tuning/compare.py --a "$ME" --b "$OPP" --seeds "$SEEDS" --start "$START" \
        --workers "$WORKERS" "${LOG_OPT[@]}" $EXTRA_ARGS 2>&1 | tee "$RAW"
  STATUS=${PIPESTATUS[0]}
  MINUTES=$(( (SECONDS - T0 + 30) / 60 ))

  # clean file: turn the \r progress updates into lines, then drop them
  tr '\r' '\n' < "$RAW" | grep -v -E '^ *[0-9]+/[0-9]+ games' > "$RES"
  rm -f "$RAW"

  if [ "$STATUS" -ne 0 ]; then
    echo "[$N/${#AGENTS[@]}] FAILED  $OPP (exit $STATUS, see $RES)" | tee -a "$SUMMARY"
    continue
  fi

  # one line per opponent in the summary: the part of A's result line after "label :"
  LINE="$(grep '^A:' "$RES" | sed 's/^A: .* : *//')"
  printf '%-34s %s  (%s min)\n' "$OPP" "$LINE" "$MINUTES" | tee -a "$SUMMARY"
  if [ "$GAME_LOGS" = "1" ] && [ -d "$GDIR" ]; then
    LOSSES="$(ls "$GDIR" | grep -c 'loss')"
    echo "    game logs: $GDIR  ($LOSSES of $SEEDS seed files contain a loss; look for names with 'loss')" | tee -a "$SUMMARY"
  fi
done

TOTAL=$(( (SECONDS - T_ALL + 30) / 60 ))
{
  echo "------------------------------------------------------------------------------------------"
  echo "score = your agent's (W + 0.5*D) / games, with a 95% interval; ACCEPT a result only if the"
  echo "lower end of the interval is above 50%. total time: ${TOTAL} min"
} | tee -a "$SUMMARY"

echo
echo "results in $OUT/  (summary.txt + one file per opponent)"
