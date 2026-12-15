"""Record scripted pick-and-place demos into a local LeRobotDataset (v3 format).
Usage: record_scripted.py OUT_ROOT TASK_ID N_EPISODES"""
import sys, time, numpy as np
sys.path.insert(0, "/root/work")
from scripted_expert import ScriptedPickPlace
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_task_env
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root, task_id, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cfg = LiberoEnvConfig(task="libero_object", task_ids=[task_id], observation_height=256, observation_width=256)
env = make_task_env(cfg, "libero_object", task_id, n_envs=1)
img = {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channels"]}
features = {
    "observation.images.image": img, "observation.images.image2": img,
    "observation.state": {"dtype": "float32", "shape": (8,), "names": None},
    "action": {"dtype": "float32", "shape": (7,), "names": None},
}
ds = LeRobotDataset.create(repo_id="local/libero_object_scripted", fps=20, features=features, root=root, robot_type="panda", use_videos=True)

def positions(r, name):
    return np.asarray(r.sim.data.body_xpos[r.obj_body_id[name]])

kept, t0 = 0, time.time()
for ep in range(n):
    obs, _ = env.reset(seed=ep)
    r = env._envs[0]._env.env
    obj, box = r.obj_of_interest
    task = env._envs[0].task_description
    pol = ScriptedPickPlace(obj, box)
    buf, ok = [], False
    for t in range(400):
        s = {"robot0_eef_pos": obs["observation.state"][0][:3], f"{obj}_pos": positions(r, obj), f"{box}_pos": positions(r, box)}
        a = pol.act(s)
        buf.append({"observation.images.image": obs["observation.images.image"][0], "observation.images.image2": obs["observation.images.image2"][0],
                    "observation.state": obs["observation.state"][0].astype(np.float32), "action": a, "task": task})
        obs, rew, term, trunc, info = env.step(a[None])
        if np.any(info["is_success"]): ok = True; break
    if ok:  # keep successful demos only, as human demo datasets do
        for f in buf: ds.add_frame(f)
        ds.save_episode(); kept += 1
    print(f"ep {ep}: success={ok} frames={len(buf)} kept={kept} elapsed={time.time()-t0:.0f}s", flush=True)
ds.finalize()
print("DONE kept", kept, "of", n)
