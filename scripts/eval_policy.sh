#!/usr/bin/env bash
# Closed-loop evaluation: run a trained policy in the LIBERO simulator and count successes.
# Usage: scripts/eval_policy.sh CHECKPOINT_DIR TASK_ID N_EPISODES OUTPUT_DIR [extra lerobot-eval flags...]
# CHECKPOINT_DIR is .../checkpoints/<step>/pretrained_model
set -euo pipefail
CKPT="$1"; TASK_ID="$2"; N="$3"; OUT="$4"; shift 4
export MUJOCO_GL=egl
# Images are rendered at 256x256 to match the training data (the env default is 360x360).
# Simulators run one batch at a time in this process: in parallel worker processes they ran out of RAM.
# Same --seed for every policy you compare, so they face the same starting layouts.
lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=libero \
  --env.task=libero_object \
  --env.task_ids="[$TASK_ID]" \
  --env.observation_height=256 --env.observation_width=256 \
  --eval.n_episodes="$N" \
  --eval.batch_size="${EVAL_BATCH:-2}" \
  --eval.use_async_envs=false \
  --env.max_parallel_tasks=1 \
  --seed=1000 \
  --output_dir="$OUT" \
  "$@"
