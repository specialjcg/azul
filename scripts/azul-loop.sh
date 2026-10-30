#!/usr/bin/env bash
# azul-loop.sh <generations>
#
# Runs generations of self-play, training and arena in $DATA, from the
# generation named in $DATA/best. Each generation k:
#   1. self-play with the best model into gen<k>/, one part per GPU;
#   2. trains model-gen<k>.bpk from the best model's weights, on the
#      shards of the last $WINDOW generations plus $EXTRA_DATA, on the
#      first GPU, while the others already play their part of gen<k+1>
#      with the same best model;
#   3. plays it against the best model, promoting it only on a Stronger
#      SPRT verdict; with $MULTI_ARENA, also plays it against greedy at
#      more players (see below).
# Finished steps leave a marker in gen<k>/, so a rerun resumes where the
# last one stopped. One line per generation goes to $DATA/loop.log.
set -euo pipefail

GENERATIONS=${1:?usage: azul-loop.sh <generations>}
DATA=${DATA:-$HOME/azul-data}
BIN=${BIN:-$HOME/azul/target/release}
GPUS=(${GPUS:-0 1 2})
GAMES=${GAMES:-20000}
ITERATIONS=${ITERATIONS:-200}
# Simulations per move in the arena, kept apart so that generations stay
# comparable when self-play searches deeper.
ARENA_ITERATIONS=${ARENA_ITERATIONS:-$ITERATIONS}
SELFPLAY_PRECISION=${SELFPLAY_PRECISION:-half}
# Extra self-play options, e.g. "--fast 50 --full-fraction 0.25".
SELFPLAY_OPTIONS=${SELFPLAY_OPTIONS:-}
WINDOW=${WINDOW:-2}
EXTRA_DATA=${EXTRA_DATA:-faience}
EPOCHS=${EPOCHS:-10}
TRAIN_OPTIONS=${TRAIN_OPTIONS:---value-weight 0.5 --weight-decay 0.01 --dropout 0.1}
ARENA_GAMES=${ARENA_GAMES:-3000}
# Optional "<players>:<games>": each generation also faces greedy at that
# many players, and is promoted when it beats the best model's score there,
# kept in $DATA/best-<players>p, unless the two-player SPRT, then a
# guard against losing more than 20 Elo, finds it weaker.
MULTI_ARENA=${MULTI_ARENA:-}
if [[ -n $MULTI_ARENA ]]; then
  SPRT=${SPRT:--20,0}
else
  SPRT=${SPRT:-0,15}
fi
# A GPU using more memory than this is taken by someone else.
BUSY_MIB=${BUSY_MIB:-500}

cd "$DATA"
[[ -f best ]] || { echo "missing $DATA/best (e.g. echo 4 > best)" >&2; exit 1; }
[[ -f loop-next ]] || echo $(($(cat best) + 1)) > loop-next
if [[ -n $MULTI_ARENA ]]; then
  MULTI_PLAYERS=${MULTI_ARENA%%:*}
  MULTI_GAMES=${MULTI_ARENA#*:}
  MULTI_BEST=best-${MULTI_PLAYERS}p
  [[ -f $MULTI_BEST ]] || {
    echo "missing $DATA/$MULTI_BEST, the best model's score against greedy (e.g. echo 55.2 > $MULTI_BEST)" >&2
    exit 1
  }
fi

log() { echo "$(date '+%F %T') $*" >&2; }

# Waits until no one else uses the given GPUs.
wait_gpus() {
  local gpu used
  for gpu in "$@"; do
    while used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) &&
      ((used > BUSY_MIB)); do
      log "GPU $gpu busy ($used MiB), waiting"
      sleep 60
    done
  done
}

PER_PART=$(((GAMES + ${#GPUS[@]} - 1) / ${#GPUS[@]}))
# Background self-play of the next generation, started during training.
AHEAD_PID=
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

# Plays part <index> of generation <k> with model <best> on its GPU.
selfplay_part() {
  local k=$1 best=$2 index=$3 dir=gen$1/part$3
  [[ -f $dir/.done ]] && return
  rm -rf "$dir" && mkdir -p "$dir"
  wait_gpus "${GPUS[index]}"
  CUDA_VISIBLE_DEVICES=${GPUS[index]} "$BIN/azul-selfplay" "$PER_PART" "$ITERATIONS" "$dir" \
    $((k * 1000000 + index * PER_PART)) "model-gen$best.bpk" $SELFPLAY_PRECISION $SELFPLAY_OPTIONS \
    > "selfplay-gen$k-$index.log" 2>&1
  touch "$dir/.done"
}

# Plays the parts of generation <k> missing so far.
selfplay() {
  local k=$1 best=$2 pids=() index pid
  if [[ -n $AHEAD_PID ]]; then
    wait "$AHEAD_PID"
    AHEAD_PID=
  fi
  for index in "${!GPUS[@]}"; do
    selfplay_part "$k" "$best" "$index" &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
}

# Starts the parts of generation <k> that do not need the first GPU.
selfplay_ahead() {
  local k=$1 best=$2
  (
    pids=()
    for index in "${!GPUS[@]}"; do
      ((index == 0)) && continue
      selfplay_part "$k" "$best" "$index" &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
  ) &
  AHEAD_PID=$!
}

train() {
  local k=$1 best=$2 mix=mix$1 source shard
  [[ -f gen$k/.train.done ]] && return
  rm -rf "$mix" && mkdir -p "$mix"
  for source in $(seq "$((k - WINDOW + 1))" "$k" | sed 's/^/gen/') $EXTRA_DATA; do
    [[ -d $source ]] || continue
    find "$source" -name '*.bin' | while read -r shard; do
      ln -sf "../$shard" "$mix/${shard//\//-}"
    done
  done
  wait_gpus "${GPUS[0]}"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} "$BIN/azul-train" $TRAIN_OPTIONS \
    "$mix" "model-gen$k.bpk" "$EPOCHS" "model-gen$best.bpk" > "train-gen$k.log" 2>&1 || return 1
  [[ -f model-gen$k.bpk ]] || return 1
  touch "gen$k/.train.done"
}

arena() {
  local k=$1 best=$2
  [[ -f gen$k/.arena.done ]] && return
  wait_gpus "${GPUS[0]}"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} "$BIN/azul-arena" "$ARENA_GAMES" \
    "puct:$ARENA_ITERATIONS:model-gen$k.bpk" "puct:$ARENA_ITERATIONS:model-gen$best.bpk" --sprt "$SPRT" --half \
    > "arena-gen$k-gen$best.log" 2>&1
  touch "gen$k/.arena.done"
}

# Plays generation <k> against greedy at $MULTI_PLAYERS players.
multi_arena() {
  local k=$1
  [[ -f gen$k/.multi-arena.done ]] && return
  wait_gpus "${GPUS[0]}"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} "$BIN/azul-arena" "$MULTI_GAMES" \
    "puct:$ARENA_ITERATIONS:model-gen$k.bpk" greedy --players "$MULTI_PLAYERS" --half \
    > "arena-gen$k-greedy-${MULTI_PLAYERS}p.log" 2>&1
  touch "gen$k/.multi-arena.done"
}

# Whether the generation just measured replaces the best model.
promoted() {
  if [[ -z $MULTI_ARENA ]]; then
    [[ $verdict == Stronger ]]
  else
    [[ $verdict != NotStronger && -n $multi ]] &&
      awk -v new="$multi" -v old="$(cat "$MULTI_BEST")" 'BEGIN { exit !(new > old) }'
  fi
}

for _ in $(seq "$GENERATIONS"); do
  k=$(cat loop-next)
  best=$(cat best)
  started=$SECONDS
  log "gen$k: self-play with gen$best"
  selfplay "$k" "$best"
  log "gen$k: training, gen$((k + 1)) self-play ahead"
  selfplay_ahead "$((k + 1))" "$best"
  if ! train "$k" "$best"; then
    log "gen$k: training failed, see train-gen$k.log"
    echo "$(date '+%F %T') gen$k: training failed -> rejected; $(((SECONDS - started) / 60)) min" >> loop.log
    echo $((k + 1)) > loop-next
    continue
  fi
  log "gen$k: arena against gen$best"
  arena "$k" "$best"
  multi=
  multi_record=
  if [[ -n $MULTI_ARENA ]]; then
    log "gen$k: arena against greedy at $MULTI_PLAYERS players"
    multi_arena "$k"
    multi_log=arena-gen$k-greedy-${MULTI_PLAYERS}p.log
    multi=$(grep -o 'score [0-9.]*' "$multi_log" | tail -1 | grep -o '[0-9.]*$' || true)
    multi_record=" ${MULTI_PLAYERS}p vs greedy: score $multi % (best $(cat "$MULTI_BEST") %);"
  fi

  arena_log=arena-gen$k-gen$best.log
  verdict=$(sed -n 's/^SPRT: LLR \(.*\), \(.*\)$/\2/p' "$arena_log")
  llr=$(sed -n 's/^SPRT: LLR \(.*\), .*$/\1/p' "$arena_log")
  score=$(grep -o 'score [0-9.]* % ± [0-9.]*' "$arena_log" | tail -1)
  record=$(grep -o '[0-9]* wins, [0-9]* losses, [0-9]* draws' "$arena_log" | tail -1)
  value=$(grep -B1 'best validation value' "train-gen$k.log" | grep -o 'validation Losses.*value: [0-9.]*' |
    tail -1 | grep -o '[0-9.]*$')
  if promoted; then
    echo "$k" > best
    if [[ -n $MULTI_ARENA ]]; then
      echo "$multi" > "$MULTI_BEST"
    fi
    decision="promoted"
  else
    decision="rejected"
  fi
  echo "$(date '+%F %T') gen$k vs gen$best: $record, $score, LLR $llr, $verdict;$multi_record -> $decision;" \
    "validation value $value; $(((SECONDS - started) / 60)) min" >> loop.log
  echo $((k + 1)) > loop-next
done
