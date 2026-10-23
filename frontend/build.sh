#!/usr/bin/env bash
# Builds the front into dist/, served by azul-server: the Elm app and the
# AI the browser runs (wasm-pack and the wasm32-unknown-unknown target).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p dist
elm make src/Main.elm --optimize --output=dist/elm.js
wasm-pack build ../crates/azul-wasm --release --target web --no-pack --out-dir "$PWD/dist/pkg"
cp static/* dist/
