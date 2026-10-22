#!/usr/bin/env bash
# Starts the server and rebuilds the front whenever an Elm or static file
# changes: `./dev.sh [port]`, then open http://localhost:<port>.
set -euo pipefail
cd "$(dirname "$0")"

port="${1:-8080}"
model="models/model-gen4.bpk"

if [[ ! -f "$model" ]]; then
    echo "Missing $model: scp gpu-ollama:~/azul-data/model-gen4.bpk models/" >&2
    exit 1
fi

build_front() {
    mkdir -p frontend/dist
    if (cd frontend && elm make src/Main.elm --output=dist/elm.js >/dev/null); then
        cp frontend/static/* frontend/dist/
        echo "[front] built at $(date +%T)"
    fi
}

front_signature() {
    find frontend/src frontend/static -type f -exec stat -c '%n %Y' {} + | sort | md5sum
}

build_front
~/.cargo/bin/cargo build --release -p azul-server
target/release/azul-server "$model" "$port" &
server=$!
trap 'kill "$server" 2>/dev/null' EXIT INT TERM

# Polling: no inotify needed. The server reads dist/ on every request,
# so a browser reload shows the new front.
signature="$(front_signature)"
while kill -0 "$server" 2>/dev/null; do
    sleep 1
    current="$(front_signature)"
    if [[ "$current" != "$signature" ]]; then
        signature="$current"
        build_front
    fi
done
