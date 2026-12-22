#!/bin/bash
# Keeps the live recorder running (see docs/LIVE_RECORDER.md, Section 7).
#
#  - `caffeinate -i` stops the Mac from going to sleep while this runs, which
#    otherwise freezes the recorder (it only advances while the Mac is awake).
#  - The loop restarts the recorder if it ever crashes, after a short pause.
#  - Press Ctrl-C once to stop everything cleanly.
#
# Tip: keep the laptop plugged in with the lid open. A closed lid on battery
# still sleeps the machine even under caffeinate.
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/bin/python
while true; do
  caffeinate -i "$PY" scripts/recorder/record_live.py "$@"
  code=$?
  # exit code 3 = another recorder already holds the lock; 0 = a deliberate stop. Do not loop on those.
  if [ "$code" -eq 0 ] || [ "$code" -eq 3 ] || [ "$code" -eq 130 ]; then break; fi
  echo "recorder exited with code $code; restarting in 10 s" >&2
  sleep 10
done
