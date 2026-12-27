#!/bin/bash
# Learning queue of the extended filter: queue.sh PART   (PART 0, 1, 2; three programs side by side; finished files are skipped, so it can be started again after a power cut)
cd "$(dirname "$0")/../../.." || exit 1
L="python3 -W ignore -B experiments/limits_2026-12-25/xkf/learn.py"
while read -r job; do [ -n "$job" ] && $L $job "$1"/3; done < experiments/limits_2026-12-25/xkf/jobs.txt
echo "exit $? $(date '+%F %T')"
