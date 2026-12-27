#!/bin/bash
# Everything that is still to run, one after the other.  START ONLY WHEN THE USER SAYS SO.   bash experiments/run_queue.sh [check]      log: logs/run_queue.log
# Can be started again at any time: finished parts are kept.  Stops if the laptop is not charging and the battery is below 30 %.
cd "$(dirname "$0")/.." || exit 1
B=/sys/class/power_supply; say() { echo "$(date '+%F %T') $*" | tee -a logs/run_queue.log; }
low() { [ "$(cat $B/AC/online)" = 0 ] && [ "$(cat $B/BAT0/capacity)" -lt 30 ]; }
run() { local log=$1; shift; say "start: $*"; [ "$MODE" = check ] && return 0; setsid nice -n 15 "$@" >> "$log" 2>&1 & local p=$!
  [ "$MODE" = check ] && return 0
  while kill -0 $p 2>/dev/null; do if low; then kill -- -$p; say "STOPPED: battery below 30 % and not charging"; exit 3; fi; sleep 10; done
  wait $p; local rc=$?; say "end, code $rc"; return $rc; }
MODE=$1; PY="python3 -W ignore -u -B"
if [ "$MODE" != check ] && pgrep -f "experiments/(real_ball_2025/net25|catch_2/big)\.py" > /dev/null; then say "something is running already"; exit 1; fi
say "queue ${MODE:-real}: power $(cat $B/AC/online), battery $(cat $B/BAT0/capacity) %"
# 1, 2: network on real balls (analysis).  A failure here does not stop the catch test.
run logs/real_ball_2025_net_small.log $PY experiments/real_ball_2025/net25.py small || say "network small FAILED"
run logs/real_ball_2025_net_large.log $PY experiments/real_ball_2025/net25.py large || say "network large FAILED"
# 3: the real catch test, 7 sets
run logs/catch_2_runs.log $PY experiments/catch_2/big.py all outputs/catch_mppi_2/planner || { say "catch test not finished: start the queue again"; exit 2; }
# 4: the ONE evaluation, only if all sets are ready and no result exists; then the paper
if [ "$MODE" != check ]; then
  if [ -e outputs/catch_mppi_2/result.json ]; then say "evaluated already, not again"
  elif tail -n 5 logs/catch_2_runs.log | grep -q "ALL SETS READY"; then run logs/catch_2_result.log $PY experiments/catch_2/big.py table || { say "evaluation FAILED: look first, do not repeat blindly"; exit 4; }
  else say "sets not ready, no evaluation"; exit 2; fi
  { python3 -B paper/add_net.py; python3 -B paper/add_catch_2.py && python3 -W ignore -B paper/check_numbers.py && (cd paper && latexmk -gg -pdf -interaction=nonstopmode main.tex > /dev/null 2>&1); } >> logs/run_queue.log 2>&1 && say "paper ready" || say "paper: LOOK at logs/run_queue.log"
fi
say "QUEUE FINISHED"
