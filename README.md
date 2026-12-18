# Imitation Learning for Robot Manipulation: ACT on LIBERO-Object

Training and evaluating **Action Chunking with Transformers (ACT)** policies for pick-and-place in simulation. Each policy learns from roughly 45 human demonstrations and is evaluated in closed-loop rollouts.

I trained one policy per task on three LIBERO-Object tasks using [LeRobot](https://github.com/huggingface/lerobot), on a free Kaggle T4 GPU, and evaluated each over 50 episodes with 95% Wilson confidence intervals. I then studied how the **action chunk length** used at inference affects success, and reviewed failures frame by frame.

## Headline result

Executing **20 actions per chunk** instead of LeRobot's default of 100 raised success on every task. **Task 2 went from 78% to 100%**, and tasks 0 and 1 rose from 8% to 44% and from 6% to 82%. Training stayed the same; only the inference setting changed.

| Task (demos) | Default: 100 actions/chunk | 20 actions/chunk |
|---|---|---|
| 0: alphabet soup → basket (44) | 4/50 (8%) [3–19%] | **22/50 (44%)** [31–58%] |
| 1: cream cheese → basket (45) | 3/50 (6%) [2–16%] | **41/50 (82%)** [69–90%] |
| 2: salad dressing → basket (47) | 39/50 (78%) [65–87%] | **50/50 (100%)** [93–100%] |

*Brackets are 95% Wilson intervals. All runs: 50 episodes, seed 1000, 256×256 camera images, 10,000 training steps per task.*

20 was chosen on task 0 (sweep below). Tasks 1 and 2 were not used to choose it, so their gains are the fair test.

### Chunk-length sweep (task 0)

| Actions executed per chunk | Success |
|---|---|
| 100 (default) | 4/50 (8%) |
| 50 | 6/50 (12%) |
| 30 | 9/50 (18%) |
| **20** | **22/50 (44%)** |
| 10 | 9/50 (18%) |
| 1, with temporal ensembling (coeff 0.01) | 8/50 (16%) |

The best value sits between the extremes. My hypothesis, not yet tested: long chunks run open-loop too long to correct a missed grasp, and very short chunks replan so often that the motion loses its coherence. Temporal ensembling, the averaging method from the ACT paper, didn't beat a well-chosen chunk length here.

## Failure analysis

Task 0 failed most often, so I reviewed still frames from every failure that has a video: 6 at 20 actions per chunk and 8 at 10.

| Failure type | Count |
|---|---|
| **Missed the grasp** (reached the right object, closed on nothing) | **14 / 14** |
| Picked up, then dropped | 0 |
| Froze or wandered from the start | 0 |
| Picked the wrong object | 0 |

The policy always went for the correct object, so it isn't confused about which object to pick. The bottleneck is grasp precision on the can. After a miss, the arm tended to hover, retry, knock over nearby objects or go to the basket empty. Whether the demonstrations ever show a re-grasp hasn't been checked yet.

## Limitations

- One seed and one training run per task, so run-to-run variance isn't measured.
- LeRobot gives episode *i* LIBERO's fixed starting layout *i*, so every configuration faces the same 50 layouts. A different eval seed does not give new layouts.
- Only the first 10 episodes of each evaluation are saved as video, so the failure review covers those.

## Setup

- **Policy:** ACT (transformer encoder-decoder trained as a CVAE) with an ImageNet-pretrained ResNet-18 image backbone (LeRobot's default), one policy per task. ACT has no language input, so each task gets its own model.
- **Data:** `lerobot/libero` (LIBERO-Object subset), pinned to dataset revision `a1aaacb7`. Inputs are an agent-view camera, a wrist camera and an 8-D robot state; the output is a 7-D action.
- **Training:** 10,000 steps, batch 32, seed 1000, constant learning rate 1e-5, checkpoints every 2,000 steps. About 1.5 hours per task on one T4. Final training loss 0.126 to 0.139.
- **Evaluation:** `lerobot-eval` on LIBERO-Object, 50 episodes per configuration, seed 1000.
- **Code:** LeRobot pinned to commit `8912ef53`.

## Engineering notes

- **GPU rendering on Kaggle:** EGL defaulted to the Mesa CPU renderer (llvmpipe), so a 50-episode evaluation took about 47 minutes. Pointing the EGL vendor config at NVIDIA's `libEGL_nvidia.so` brought it to about 4.5 to 8 minutes.
- **Fault-tolerant training:** Kaggle ended a session after task 2's step-8,000 checkpoint. I resumed from that checkpoint and its config with `--resume=true` and finished without retraining.
- **Reproducibility:** the code commit, dataset revision and seeds are pinned, and each configuration's success rate is reported with a confidence interval rather than as a single number.

## Repo layout
```
configs/tasks.yaml          the three tasks, dataset, pinned LeRobot commit
configs/act_t4.env          ACT hyperparameters for a free T4
notebooks/02_act_libero_object_kaggle.ipynb  the notebook to run on Kaggle's free GPU
notebooks/02_act_libero_object_colab.ipynb   same notebook for Colab
notebooks/runs/02_kaggle_run_record_dec16-17.ipynb  the executed Kaggle notebook (working copy; only the last session's output survived, which covers task 2)
scripts/select_episodes.py  find a task's episodes inside a multi-task dataset
scripts/train_act.sh        lerobot-train wrapper (one task)
scripts/eval_policy.sh      lerobot-eval wrapper (closed-loop success)
scripts/summarize_eval.py   eval_info.json files -> results table with Wilson CIs
scripts/sim_smoke.py        build LIBERO-Object envs on CPU, save frames
scripts/scripted_expert.py  hand-written pick-and-place controller (pipeline tests only)
scripts/record_scripted.py  record scripted demos into a LeRobot dataset
docs/session-01-log.md      session 1: CPU pipeline test
docs/session-02-log.md      session 2: training, evaluation and failure review on Kaggle
results/session-01/         smoke-test outputs (frames, videos, JSON)
```

## Quick start (Linux, Python 3.13)
The easiest path is `notebooks/02_act_libero_object_kaggle.ipynb` on a free Kaggle GPU. To run locally:
```bash
git clone https://github.com/huggingface/lerobot.git && cd lerobot
git checkout 8912ef53d00283fb39fcceeeda51c014ad547f6a
pip install -e ".[libero,training,av-dep]"
export MUJOCO_GL=egl          # headless rendering; needs libegl1 (or use osmesa)
cd /path/to/this/repo
python scripts/sim_smoke.py results/smoke                     # simulator check, CPU is fine
bash scripts/train_act.sh 0 runs/act_task0                    # GPU
bash scripts/eval_policy.sh runs/act_task0/checkpoints/last/pretrained_model 0 50 eval/act_task0 --policy.n_action_steps=20
python scripts/summarize_eval.py eval/*
```

## Plan
| # | Session | Status |
|---|---|---|
| 1 | Setup and CPU pipeline test | done |
| 2 | ACT on 3 LIBERO-Object tasks, chunk-length study, failure review | done |
| 3 | Diffusion Policy on the same tasks | next |
| 4 | Demo-count ablation (10/25/50 demos) | planned |
| 5 | LIBERO-plus robustness (camera, lighting, layout changes) | planned |
| 6 | One language-conditioned policy across tasks (e.g., SmolVLA) | planned |
| 7 | Write-up and short video | planned |

Also on the list: more training steps, image augmentation and a check of the demonstrations for task 0, aimed at grasp precision.

## References

- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), RSS 2023.
- Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, NeurIPS 2023 Datasets & Benchmarks.
- Chi et al., *Diffusion Policy*, RSS 2023.
- Hugging Face LeRobot.
