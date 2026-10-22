#!/usr/bin/env bash
# bench.sh <dir> <port> <simulations> <moves>
#
# Starts <dir>/azul-server on <dir>/model.bpk as nobody, on 127.0.0.1:<port>,
# lets the AI play <moves> moves of one game at <simulations> each and prints
# the time of each, then stops the server. Run on the VPS by bench.yml.
set -euo pipefail

DIR=${1:?usage: bench.sh <dir> <port> <simulations> <moves>}
PORT=${2:?}
SIMULATIONS=${3:?}
MOVES=${4:?}
URL=http://127.0.0.1:$PORT

echo "CPU: $(nproc) x $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
free -m | sed -n 1,2p
if ss -ltn | grep -q ":$PORT "; then
  echo "port $PORT already taken" >&2
  exit 1
fi

chmod 755 "$DIR" && chmod 644 "$DIR/model.bpk" && chmod 755 "$DIR/azul-server"
runuser -u nobody -- "$DIR/azul-server" "$DIR/model.bpk" "$PORT" "$DIR/static" &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 50); do
  curl -sf "$URL/health" > /dev/null && break
  sleep 0.2
done

id=$(curl -sf -X POST -H 'content-type: application/json' -d '{"seed":1}' "$URL/api/games" |
  grep -o '"id":[0-9]*' | cut -d: -f2)
for move in $(seq "$MOVES"); do
  seconds=$(curl -sf -o /dev/null -w '%{time_total}' -X POST -H 'content-type: application/json' \
    -d "{\"simulations\":$SIMULATIONS}" "$URL/api/games/$id/ai") || break
  echo "move $move: ${seconds}s at $SIMULATIONS simulations"
done
echo "peak memory: $(grep VmHWM /proc/$SERVER/status | awk '{print $2 / 1024 " MiB"}')"
