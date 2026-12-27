#!/usr/bin/env bash
# Start / stop the 4-card Strata server on debeloshi.
#   Qwen4-35B-A3B UD-Q4_K_XL · 4x MI25 (gfx900) · 1M context · MTP K=4 + DFlash2 drafter
#   Profile: ~/qwen4-data/profiles/main-4card-gpu0-1-2-3.json   (env/args live there)
# Goes through the repo's run.sh (ldd/numactl checks, engine load), waits for /health "loaded": true.
#
# Usage: ./start_strata.sh [options]
#   -p, --port N      HTTP port (default 9931)
#   -H, --host ADDR   bind address (default 100.66.99.10, tailscale IP)
#   -c, --ctx N       context length for this run only (default: the profile's, 1048576)
#   -f, --fg          run in the foreground (Ctrl+C stops it)
#   -s, --stop        stop the running server and exit
#   -n, --dry-run     print what would be started, start nothing
#   -h, --help        this help
#
# Examples:
#   ./start_strata.sh              # start; API at http://100.66.99.10:9931/v1
#   ./start_strata.sh -f           # foreground
#   ./start_strata.sh -s           # stop
#   ./start_strata.sh -c 262144    # this run with a smaller context
set -euo pipefail

REPO="$HOME/Scream-MI25"
STRATA_DIR="$REPO/strata-v0.2.9"
DATA="$HOME/qwen4-data"
PROFILE="$DATA/profiles/main-4card-gpu0-1-2-3.json"
LOG_DIR="$HOME/logs"
PY="$STRATA_DIR/.venv/bin/python"

PORT=9931
HOST=100.66.99.10
CTX=''
FG=0
STOP=0
DRY=0

die() { echo "[ERROR] $*" >&2; exit 1; }
usage() { awk 'NR>1 && /^#/{sub(/^# ?/,""); print; next} NR>1{exit}' "$0"; exit 0; }

while [ $# -gt 0 ]; do
  case "$1" in
    -p|--port)    PORT=${2:?--port needs a value}; shift 2 ;;
    -H|--host)    HOST=${2:?--host needs a value}; shift 2 ;;
    -c|--ctx)     CTX=${2:?--ctx needs a value}; shift 2 ;;
    -f|--fg)      FG=1; shift ;;
    -s|--stop)    STOP=1; shift ;;
    -n|--dry-run) DRY=1; shift ;;
    -h|--help)    usage ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
done

[ -f "$REPO/run.sh" ] || die "$REPO/run.sh not found"
[ -f "$PROFILE" ]     || die "profile not found: $PROFILE"
[ -x "$PY" ]          || die "no venv python in $STRATA_DIR"
[[ "$PORT" =~ ^[0-9]+$ ]] || die "--port must be a number"

# ------------------------------------------------------------------ stop
stop_instances() {
  local p pid killed=0
  # the HTTP server holding the port (its children: engine + vision helper)
  for pid in $(pgrep -f "serve/server\.py --engine .*--port ${PORT}( |\$)" || true); do
    kill -TERM "$pid" 2>/dev/null && killed=1
  done
  sleep 1
  # leftovers: engine and the vision helper outlive a killed server
  for p in 'strata-split-4 --serve' 'qwen4-data/build-vision/bin/strata-vision'; do
    for pid in $(pgrep -f "$p" || true); do
      kill -TERM "$pid" 2>/dev/null && killed=1
    done
  done
  [ "$killed" = 1 ] && echo "stopped" || echo "nothing was running on :$PORT"
}

if [ "$STOP" = 1 ]; then
  stop_instances
  exit 0
fi

# ------------------------------------------------------------------ profile (context override)
CFG=$PROFILE
if [ -n "$CTX" ]; then
  CFG="$DATA/profiles/runtime-4card-$CTX.json"
  "$PY" - "$PROFILE" "$CFG" "$CTX" <<'PY'
import json, sys
src, dst, ctx = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(src))
a = d["args"]
a[a.index("--max-context") + 1] = ctx
json.dump(d, open(dst, "w"), indent=1)
PY
fi

RUN_ARGS=(run.sh "$DATA" --strata "$STRATA_DIR" --config "$CFG" --port "$PORT" --host "$HOST")

# ------------------------------------------------------------------ state checks
if pgrep -f "serve/server\.py --engine .*--port ${PORT}( |\$)" >/dev/null 2>&1; then
  echo "a strata server is already on :$PORT — stopping it first"
  stop_instances
fi
for _ in $(seq 1 15); do
  ss -tln | grep -q ":$PORT " || break
  echo "  waiting for :$PORT to be released..."
  sleep 1
done
if ss -tln | grep -q ":$PORT "; then
  die "port $PORT is held by another process (not a strata server)"
fi

if [ "$DRY" = 1 ]; then
  echo "[DRY] cd $REPO && bash ${RUN_ARGS[*]}"
  "$PY" - "$CFG" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
a = d["args"]
print("  context :", a[a.index("--max-context") + 1])
print("  exe     :", d["exe"])
print("  log     :", d["log"])
print("  gpus    :", d["gpu"])
print("  env     :", {k: v for k, v in d.get("env", {}).items() if "DFLASH" in k or "RING_SM" in k})
PY
  exit 0
fi

# ------------------------------------------------------------------ launch
export ROCM_PATH=/opt/rocm
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib/rocblas/library
export PATH="/opt/rocm/bin:$PATH"
export PYTHONUNBUFFERED=1
ulimit -c 0
mkdir -p "$LOG_DIR" "$DATA/logs"
SERVER_LOG="$LOG_DIR/strata-server-$PORT.log"
ENGINE_LOG=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["log"])' "$CFG")

cd "$REPO"
if [ "$FG" = 1 ]; then
  exec bash "${RUN_ARGS[@]}"
fi

nohup bash "${RUN_ARGS[@]}" > "$SERVER_LOG" 2>&1 < /dev/null &
echo "starting (load ≈25–60 s); server log: $SERVER_LOG"
echo "                    engine log: $ENGINE_LOG"

for _ in $(seq 1 120); do
  h=$(curl -sf -m 3 "http://$HOST:$PORT/health" || true)
  if echo "$h" | grep -q '"loaded": *true'; then
    ctx=$(echo "$h" | grep -o '"max_context": *[0-9]*' | grep -o '[0-9]*')
    echo "[OK] http://$HOST:$PORT/v1   (context $ctx)"
    tail -3 "$ENGINE_LOG" | grep -e 'loaded in' | tail -1 || true
    exit 0
  fi
  sleep 2
done

echo "[ERROR] not loaded after ~4 min. Last lines of $SERVER_LOG:" >&2
tail -n 20 "$SERVER_LOG" >&2
echo "(engine log: $ENGINE_LOG)" >&2
exit 1
