"""Smoke test: build LIBERO-Object envs through LeRobot, step them, save frames.
Runs on CPU with MUJOCO_GL=egl. No policy, no dataset: random-ish actions."""
import os, sys, time, json
import numpy as np, imageio
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_task_env

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
report = {}
for task_id in [0, 1, 2]:
    cfg = LiberoEnvConfig(task="libero_object", task_ids=[task_id], observation_height=256, observation_width=256)
    t0 = time.time()
    env = make_task_env(cfg, "libero_object", task_id, n_envs=1)
    t_make = time.time() - t0
    obs, info = env.reset(seed=0)
    desc = None
    try:
        desc = env.call("task_description")[0]
    except Exception as e:
        desc = f"(n/a: {e})"
    def flat(d, p=""):
        o = {}
        for k, v in d.items():
            if isinstance(v, dict): o.update(flat(v, p + k + "."))
            else: o[p + k] = v
        return o
    print("obs keys:", {k: getattr(v, "shape", type(v)) for k, v in flat(obs).items()}, flush=True)
    frames = []
    rng = np.random.default_rng(0)
    t0 = time.time(); steps = 60
    for i in range(steps):
        a = np.clip(rng.normal(0, 0.3, size=(1, 7)), -1, 1).astype(np.float32)
        obs, r, term, trunc, info = env.step(a)
        fo = flat(obs)
        imgs = [k for k in sorted(fo) if np.asarray(fo[k]).ndim == 4]
        frames.append(np.concatenate([np.asarray(fo[k])[0] for k in imgs], axis=1))
    t_step = (time.time() - t0) / steps
    imageio.mimsave(f"{out}/libero_object_task{task_id}_random.mp4", frames, fps=20)
    imageio.imwrite(f"{out}/libero_object_task{task_id}_first_frame.png", frames[0])
    report[task_id] = dict(description=desc, make_s=round(t_make, 1), sec_per_step=round(t_step, 3),
                           obs_shapes={k: list(np.asarray(v).shape) for k, v in fo.items()}, image_keys=imgs,
                           action_space=str(env.single_action_space), success_after_random=bool(np.any(info.get("is_success", False))) if isinstance(info, dict) else None)
    env.close()
    print(task_id, json.dumps(report[task_id]), flush=True)
json.dump(report, open(f"{out}/sim_smoke_report.json", "w"), indent=2)
