# Session 1 log: setup and smoke test (Dec 15, 2026, overnight)

Machine: cloud Linux box, 4 CPU cores, 15 GB RAM, **no GPU**. Python 3.12, LeRobot main @ `8912ef53` (v0.7.2), PyTorch 2.15.0.

## What ran
| Step | Result | Measured |
|---|---|---|
| Install `lerobot[libero,training,av-dep]` | OK | ~30 s with uv |
| Headless MuJoCo rendering | OK after `apt install libegl1 libosmesa6` | EGL and OSMesa both render |
| Build LIBERO-Object tasks 0-2 via LeRobot | OK | ~0.13 s per sim step at 256×256 (2 cameras), CPU |
| Random actions, 60 steps per task | OK, no success (as expected) | frames + videos in `results/session-01/` |
| Scripted pick-and-place controller (uses true object positions) | task 0: 3/3, task 2: 3/3, task 1: 0/3 | quick check, not a benchmark |
| Record scripted demos of task 0 into a LeRobot v3 dataset | OK | ~45-55 s per episode; failed attempts dropped |
| `lerobot-train` ACT, 30 steps, batch 8, CPU, backbone from scratch | OK | ~10-12 s/step; loss 42.5 → 9.37 → 6.94 at steps 10/20/30 |
| `lerobot-eval` of that checkpoint, task 0, 2 episodes | OK (pipeline) | 0/2, Wilson 95% CI 0-65.8%, ~44 s per episode |
| Colab notebook cells, run locally on CPU against the local dataset | OK | GPU and Hub parts untested here |

## What broke and how it was fixed
1. **`download.pytorch.org` and `huggingface.co` were unreachable from this machine** (network policy). Consequences: no `lerobot/libero` dataset, no pretrained policies, no ImageNet ResNet weights here. Workarounds: install everything from PyPI with `uv pip install --no-sources` (LeRobot's `pyproject.toml` points TorchCodec at the PyTorch index), and train with `--policy.pretrained_backbone_weights=null`. Colab can reach both sites, so the notebook uses the real dataset and pretrained backbone.
2. **LIBERO assets.** `hf-libero` downloads its 3D scene/object assets from the Hub on first use. Got the same assets from the official LIBERO GitHub repo (`libero/libero/assets`, commit `8f1084e`) and placed them at `~/.cache/libero/assets`, where `hf-libero` looks.
3. **No EGL/OSMesa libraries** at first (`PyOpenGL found no EGL library`). Fixed with `apt install libegl1 libosmesa6 libgl1-mesa-dri`. The `NoneType ... GetCurrentContext` messages at exit are harmless cleanup noise.
4. **`lerobot-train` needs `accelerate`**: install the `training` extra.
5. **Observation keys**: the vector env returns flat keys (`observation.images.image`, `observation.images.image2`, `observation.state`), not the nested `pixels` dict the raw env builds.
6. **Eval image size**: the LIBERO env renders 360×360 by default; the dataset is 256×256. Our eval script sets 256 so the policy sees the same image size it trained on.
7. **Scripted controller on task 1 (cream cheese)**: it carried the box to the basket, but the success check didn't fire within 400 steps. Not investigated; the scripted controller is only for pipeline tests.

## Why no real training here
ACT has 52M parameters with two ResNet-18 image encoders. At ~10 s per step on 4 CPU cores, 20,000 steps would take over two days. A T4 should be orders of magnitude faster; the notebook's timing cell measures it before the full run.

## Next (session 2)
Open `notebooks/02_act_libero_object_colab.ipynb` in Colab with a T4, run the timing cell, then train and evaluate task 0.
