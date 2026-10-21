#!/usr/bin/env bash
# Builds the front into dist/, served by azul-server.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p dist
elm make src/Main.elm --optimize --output=dist/elm.js
cp static/* dist/
