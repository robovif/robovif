#!/usr/bin/env bash
# End-to-end smoke test of the pi0.5 baseline: dataset -> norm stats -> train -> serve -> robovif-eval on one test case.
# Uses a tiny random-weight model (--variant dummy), so it needs no checkpoint download and no GPU, and its score is
# meaningless; it checks that every step runs and that robovif-eval scores all three rollouts.
#
#   OPENPI=/path/to/openpi bash baselines/pi05_openpi/smoke.sh <snapshot>/touch_in_order-object /tmp/pi05_smoke
#
# Expects the benchmark environment in <repo>/.venv (README "Installation") with openpi-client installed in it, and an
# openpi checkout with its own environment in $OPENPI/.venv (README.md in this directory). About 15 minutes on 16 CPU cores.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
SRC=${1:?local snapshot of HF dataset repo, e.g. <snapshot>/touch_in_order-object (robovif/touch_in_order-object)}
WORK=${2:?empty work directory}
MISSION=${MISSION:-touch_in_order/object}
PORT=${PORT:-8765}
OPENPI=${OPENPI:?set OPENPI to the openpi checkout}
BENCH_PY=$REPO/.venv/bin/python
OPENPI_PY=$OPENPI/.venv/bin/python
# Two instruction frames and one evaluation worker: on CPU one model call takes seconds, and the server answers one
# call at a time (a call longer than the websocket's 20 s keepalive would drop the connection).
MODEL=(--cond video --variant dummy --frames 2)

mkdir -p "$WORK"
step() { echo "=== $(date '+%T') $*"; }

step "1/5 dataset (12 episodes)"
"$BENCH_PY" "$HERE/build_dataset.py" build "$SRC" "$WORK/data" --instr-frames 2 --max-episodes 12

step "2/5 norm stats"
"$OPENPI_PY" "$HERE/pi05.py" stats --data "$WORK/data" --assets "$WORK/assets" > "$WORK/stats.log"

step "3/5 train 4 steps"
"$OPENPI_PY" "$HERE/pi05.py" train --data "$WORK/data" --assets "$WORK/assets" "${MODEL[@]}" --exp smoke \
    --steps 4 --batch 2 --warmup 1 --save-every 2 --workers 0 --ckpt-dir "$WORK/ckpt" --overwrite > "$WORK/train.log" 2>&1
CKPT=$(ls -d "$WORK"/ckpt/vif_video/smoke/[0-9]* | sort -V | tail -1)
echo "checkpoint $CKPT"

step "4/5 serve"
"$OPENPI_PY" "$HERE/pi05.py" serve --data "$WORK/data" --assets "$WORK/assets" "${MODEL[@]}" --ckpt "$CKPT" \
    --port "$PORT" > "$WORK/serve.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 360); do grep -q "server listening" "$WORK/serve.log" && break; kill -0 $SERVER || { cat "$WORK/serve.log"; exit 1; }; sleep 5; done
grep -q "server listening" "$WORK/serve.log"

step "5/5 robovif-eval, one generated test case of the train split"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
cd "$REPO"
"$REPO/.venv/bin/robovif-eval" --policy baselines.pi05_openpi.policy:Pi05Policy \
    --policy-arg server=ws://127.0.0.1:$PORT execute=10 --families "$MISSION" --splits train --cases 1 \
    --rollout-seeds 0 --cases-dir "$WORK/test_cases" --allow-generated --workers 1 --out "$WORK/eval" > "$WORK/eval.log" 2>&1
"$BENCH_PY" - "$WORK/eval/summary.json" "$MISSION" <<'EOF'
import json, sys
from vifbench.interface.suite import siblings
s = json.load(open(sys.argv[1]))
cells = s["by_key_split"]
k = siblings(sys.argv[2])
assert s["scored"] == k and s["unscored"] == 0, f"expected {k} scored rollouts, got {s['scored']} scored, {s['unscored']} unscored"
print("SMOKE OK:", {k: {x: v[x] for x in ("scored", "success_rate", "mean_progress")} for k, v in cells.items()})
EOF
