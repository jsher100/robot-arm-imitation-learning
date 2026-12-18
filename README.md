# Imitation learning for a simulated robot arm (LeRobot + LIBERO)

Teaching a 7-DoF Franka Panda arm in simulation to pick up an object and put it in a basket, by imitating human demonstrations, then measuring how often it actually succeeds and how robust it is.

**Status (Dec 17, 2026): session 2 of 7 done.** ACT trained 10,000 steps per task on a free Kaggle GPU for 3 LIBERO-Object tasks. Looking again every 20 actions instead of LeRobot's default 100 lifted success on all three: 4→22, 3→41 and 39→50 out of 50.

## Question
How well do imitation-learning policies (ACT, then Diffusion Policy) learn single pick-and-place tasks from about 40-50 demonstrations, how does success scale with the number of demonstrations, and how much do they break under camera, lighting and layout changes (LIBERO-plus)?

## Setup
- **Benchmark:** LIBERO-Object (10 tasks, same scene family, different target objects). We use tasks 0-2.
- **Data:** `lerobot/libero` on the Hugging Face Hub (1,693 human demos over 40 tasks; 2 cameras at 256×256, 8-D state, 7-D action at 20 Hz).
- **Policies:** ACT (Action Chunking with Transformers) first, Diffusion Policy second. Neither reads the task instruction, so we train one policy per task.
- **Metric:** closed-loop success rate over 50 episodes per task (LIBERO's 50 fixed starting layouts), with 95% Wilson intervals.
- **Compute:** a free GPU for training (Colab T4, or Kaggle when Colab's free limit runs out); any CPU for simulator checks.

## Plan
| # | Session | Output |
|---|---|---|
| 1 | Setup, smoke test (done) | env + pipeline verified on CPU, this repo, Colab notebook |
| 2 | ACT on 3 LIBERO-Object tasks (done) | success rates with CIs, failure review |
| 3 | Diffusion Policy, same tasks | ACT vs diffusion comparison |
| 4 | Demo-count ablation (10/25/50 demos) | success vs data curve |
| 5 | LIBERO-plus robustness | success under each perturbation |
| 6 | Stretch: SmolVLA (language-conditioned, multi-task) | one policy for all three tasks |
| 7 | Ship | clean repo, write-up, short video |

## Repo layout
```
configs/tasks.yaml          the three tasks, dataset, pinned LeRobot commit
configs/act_t4.env          ACT hyperparameters for a free T4
notebooks/02_act_libero_object_colab.ipynb   session 2, run on Colab
notebooks/02_act_libero_object_kaggle.ipynb  same notebook for Kaggle's free GPU
scripts/select_episodes.py  find a task's episodes inside a multi-task dataset
scripts/train_act.sh        lerobot-train wrapper (one task)
scripts/eval_policy.sh      lerobot-eval wrapper (closed-loop success)
scripts/summarize_eval.py   eval_info.json files -> results table with Wilson CIs
scripts/sim_smoke.py        build LIBERO-Object envs on CPU, save frames
scripts/scripted_expert.py  hand-written pick-and-place controller (pipeline tests only)
scripts/record_scripted.py  record scripted demos into a LeRobot dataset
docs/session-01-log.md      what ran in session 1, with measured numbers
docs/session-02-log.md      session 2 on Kaggle: task 0 training and evaluation
results/session-01/         smoke-test outputs (frames, videos, JSON)
```

## Quick start (Linux, Python 3.12)
```bash
git clone https://github.com/huggingface/lerobot.git && cd lerobot
git checkout 8912ef53d00283fb39fcceeeda51c014ad547f6a
pip install -e ".[libero,training,av-dep]"
export MUJOCO_GL=egl          # headless rendering; needs libegl1 (or use osmesa)
cd /path/to/this/repo
python scripts/sim_smoke.py results/smoke                     # simulator check, CPU is fine
bash scripts/train_act.sh 0 runs/act_task0                    # GPU
bash scripts/eval_policy.sh runs/act_task0/checkpoints/last/pretrained_model 0 50 eval/act_task0
python scripts/summarize_eval.py eval/*
```

## Results
Every number in this repo is measured and the run that produced it is named next to it.

**Session 1 (CPU pipeline test, not a benchmark).** ACT trained 6,000 steps on 31 scripted demos of task 0, image encoder from scratch: loss 3.09 → 0.146, but 0/10 successes at checkpoints 1K, 3K and 6K (Wilson 95% CI 0-27.8% each). Details: [`docs/session-01-log.md`](docs/session-01-log.md), [`results/session-01/cpu_eval_table.md`](results/session-01/cpu_eval_table.md).

**Session 2: ACT on 3 tasks (Kaggle T4, 10,000 steps each, 50 episodes, seed 1000).**

| Task | Demos | 100 actions per look (default) | 20 actions per look |
|---|---|---|---|
| 0: alphabet soup | 44 | 4/50 (8%, CI 3.2-18.8%) | 22/50 (44%, CI 31.2-57.7%) |
| 1: cream cheese | 45 | 3/50 (6%, CI 2.1-16.2%) | 41/50 (82%, CI 69.2-90.2%) |
| 2: salad dressing | 47 | 39/50 (78%, CI 64.8-87.2%) | 50/50 (100%, CI 92.9-100%) |

20 was chosen on task 0 (which also ran 10, 30, 50 and temporal ensembling: 9, 9, 6 and 8 of 50); tasks 1 and 2 were not used to choose it. On task 0, all 14 reviewed failures at 20 and 10 missed the first grasp on the right can; none went for the wrong object. One seed and one training run per task. Details: [`docs/session-02-log.md`](docs/session-02-log.md).

## References
- LIBERO: Liu et al., *Benchmarking Knowledge Transfer for Lifelong Robot Learning*, NeurIPS 2023 Datasets & Benchmarks.
- ACT: Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, RSS 2023.
- Diffusion Policy: Chi et al., RSS 2023.
- LeRobot: Hugging Face, github.com/huggingface/lerobot.
