#!/bin/sh
# The planner starts its helper with the program named in PROJECT_PYTHON and the arguments "-B remote.py serve METHOD CAMERA".  This script starts helper.py instead.
exec /usr/bin/python3 -B "$(dirname "$0")/helper.py" "$@"
