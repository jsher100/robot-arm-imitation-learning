# Session 2 log: ACT on LIBERO-Object task 0 (Kaggle GPU)

Every number here was measured on the run named next to it. Runs were done on a free Kaggle GPU notebook (`notebooks/02_act_libero_object_kaggle.ipynb`) on Dec 16, 2026.

## Setup
- LeRobot pinned as in `configs/tasks.yaml`; dataset `lerobot/libero`, task 0 of LIBERO-Object: 44 human demos, 6,867 frames.
- ACT with LeRobot defaults (ResNet-18 backbone, chunk size 100, constant learning rate 1e-5), batch size 32, checkpoint every 2,000 steps.

## Training: `act_task0_10k`
| Step | Loss |
|---|---|
| 500 | 1.837 |
| 10,000 | 0.132 |

10,000 steps took 1 h 28 min (about 0.52 s per step). Two earlier attempts were lost when the Kaggle session ended before the checkpoints were saved; the fix was turning on Persistence ("Files only") so `/kaggle/working` survives.

## Evaluation: same 10,000-step checkpoint
50 episodes, seed 1000, 256×256 images, batch size 2. The only change between rows is how many of the 100 planned actions the policy carries out before it looks at the cameras again (`--policy.n_action_steps`).

| Actions before looking again | Successes | 95% Wilson interval | Wall time |
|---|---|---|---|
| 100 (LeRobot default) | 4/50 (8%) | 3.2% to 18.8% | 7 m 43 s |
| 50 | 6/50 (12%) | 5.6% to 23.8% | 7 m 21 s |
| 30 | 9/50 (18%) | 9.8% to 30.8% | 7 m 29 s |
| **20** | **22/50 (44%)** | **31.2% to 57.7%** | **6 m 54 s** |
| 10 | 9/50 (18%) | 9.8% to 30.8% | 7 m 50 s |
| 1, temporal ensembling (coeff 0.01) | 8/50 (16%) | 8.3% to 28.5% | 10 m 14 s |

**Caveat:** 20 was chosen on these same 50 starting layouts. LeRobot gives episode *i* LIBERO's fixed starting layout *i* (`init_state_id = episode_index` in `sim/integrations/libero.py`, read on LeRobot main), so a different seed replays the same layouts. The fair check is tasks 1 and 2, where 20 was not tuned.

Why 10 and temporal ensembling do worse than 20 is not known yet.

## Task 1: `act_task1_10k` (the check on a task 20 was not tuned on)
Task 1 of LIBERO-Object (cream cheese, 45 demos), same training settings, 10,000 steps in 1 h 27 min.

| Step | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 |
|---|---|---|---|---|---|
| Loss | 0.529 | 0.250 | 0.186 | 0.158 | 0.139 |

| Actions before looking again | Successes | 95% Wilson interval | Wall time |
|---|---|---|---|
| 100 (LeRobot default) | 3/50 (6%) | 2.1% to 16.2% | 7 m 23 s |
| **20** | **41/50 (82%)** | **69.2% to 90.2%** | **5 m 19 s** |

The same jump on a task it wasn't chosen on. Still one seed and one training run per task.

## Failure review (100-action run)
`lerobot-eval` saves video for the first 10 episodes only. Those were reviewed as still frames:
- Episodes 1, 3, 5, 7, 9: the arm reaches the correct can, closes just off it, then carries on to the basket empty.
- Episode 0: the same miss, and it also lifted the black bottle and dropped it.
- Episode 4: success, grasped on the first try.

So the 100-action failures start with a missed grasp that the policy never corrects, which fits the gain from looking again sooner.

## Speed fix
MuJoCo was rendering on the CPU because Kaggle ships NVIDIA's EGL library without registering it. Registering it (section 2 of the Kaggle notebook) cut 50 evaluation episodes from about 47 minutes to about 8.

## Next
- Train and evaluate task 2 at 100 and 20 actions per look.
- Watch failures at 20 actions per look on task 0 to see why it trails task 1.
