#!/usr/bin/env bash
# Train ACT on one LIBERO-Object task from lerobot/libero.
# Usage: scripts/train_act.sh TASK_ID OUTPUT_DIR [extra lerobot-train flags...]
# Example: scripts/train_act.sh 0 /content/drive/MyDrive/robot-arm/runs/act_task0
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/configs/act_t4.env"
TASK_ID="$1"; OUT="$2"; shift 2
LANG=$(python - "$HERE/configs/tasks.yaml" "$TASK_ID" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
print(next(t["language"] for t in cfg["tasks"] if t["id"] == int(sys.argv[2])))
PY
)
EPISODES=$(python "$HERE/scripts/select_episodes.py" --repo-id lerobot/libero --task "$LANG")
echo "task $TASK_ID: \"$LANG\" -> episodes $EPISODES"
export MUJOCO_GL=egl
lerobot-train \
  --policy.type=act \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.chunk_size="$CHUNK_SIZE" \
  --policy.n_action_steps="$N_ACTION_STEPS" \
  --dataset.repo_id=lerobot/libero \
  --dataset.episodes="$EPISODES" \
  --output_dir="$OUT" \
  --steps="$STEPS" --batch_size="$BATCH_SIZE" \
  --save_freq="$SAVE_FREQ" --log_freq="$LOG_FREQ" \
  --num_workers="$NUM_WORKERS" --seed="$SEED" \
  --env_eval_freq=0 \
  "$@"
