"""A hand-written (scripted) pick-and-place controller for LIBERO-Object.
It cheats: it reads exact object positions from the simulator, which a learned policy
never sees. We use it only to generate demonstrations for a pipeline test."""
import numpy as np

def raw_state(r):
    o = r._get_observations()
    return {k: np.asarray(v) for k, v in o.items() if "image" not in k}

class ScriptedPickPlace:
    def __init__(self, obj, container, gain=10.0):
        self.obj, self.container, self.gain = obj, container, gain
        self.phase, self.t = 0, 0
    def _move(self, eef, target, grip):
        d = np.clip(self.gain * (target - eef), -1, 1)
        return np.concatenate([d, np.zeros(3), [grip]]).astype(np.float32), np.linalg.norm(target - eef)
    def act(self, s):
        eef = s["robot0_eef_pos"]; obj = s[f"{self.obj}_pos"]; box = s[f"{self.container}_pos"]
        self.t += 1
        if self.phase == 0:   # hover above object, gripper open
            a, err = self._move(eef, obj + [0, 0, 0.10], -1)
            if err < 0.01: self.phase, self.t = 1, 0
        elif self.phase == 1: # descend
            a, err = self._move(eef, obj + [0, 0, 0.0], -1)
            if err < 0.008 or self.t > 60: self.phase, self.t = 2, 0
        elif self.phase == 2: # close gripper
            a, _ = self._move(eef, eef, 1)
            if self.t > 15: self.phase, self.t = 3, 0
        elif self.phase == 3: # lift
            a, err = self._move(eef, np.array([eef[0], eef[1], obj[2] + 0.20]), 1)
            if err < 0.01 or self.t > 60: self.phase, self.t = 4, 0
        elif self.phase == 4: # carry above container
            a, err = self._move(eef, box + [0, 0, 0.20], 1)
            if err < 0.015 or self.t > 120: self.phase, self.t = 5, 0
        else:                 # release
            a, _ = self._move(eef, box + [0, 0, 0.20], -1)
        return a
