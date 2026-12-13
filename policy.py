"""Offline RBQ-10 joint references from the two released ONNX graphs."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).resolve().parent / "models"
# HR is the reference leg. Phase offsets for HL, FR and FL are 0.5, 0.5 and 0.
PHASES = 2 * np.pi * np.array([0.5, 0.5, 0.0])
TROT = np.r_[2.1 / 2, 0.5, 0.10 / 0.10, np.sin(PHASES), np.cos(PHASES)].astype(np.float32)
MASK = np.ones((1, 1), dtype=np.float32)


def _session(name, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(MODELS / name), sess_options=options,
                                providers=["CPUExecutionProvider"])


def _vector(x, size, name):
    v = np.asarray(x, dtype=np.float64)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return v


class TrotPolicy:
    """One instance per independent history. No robot I/O or timing loop."""

    def __init__(self, mode="latent", seed=0):
        if mode not in ("base", "latent"):
            raise ValueError("mode must be 'base' or 'latent'")
        cfg = json.loads((MODELS / "deploy.json").read_text(encoding="utf-8"))
        self.q0 = np.asarray(cfg["default_joint_pos"])
        self.horizon = cfg["obs_horizon"]
        self.w_shape = (1, *cfg["latent_shape"])
        self.scale = cfg["action_scale"]
        self.clip = cfg["clip_actions"]
        self.dp = _session("policy_cfg2.onnx", 2)
        self.actor = _session("latent_policy.onnx", 1) if mode == "latent" else None
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """Clear the observation and action history between episodes."""
        self.history = None
        self.last_action = np.zeros(12, dtype=np.float32)

    def step(self, gyro, quat, q, dq, cmd):
        """Return 12 target angles in radians. Quaternion order is (w, x, y, z)."""
        gyro = _vector(gyro, 3, "gyro")
        quat = _vector(quat, 4, "quat")
        q = _vector(q, 12, "q")
        dq = _vector(dq, 12, "dq")
        cmd = _vector(cmd, 3, "cmd")
        if not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-3):
            raise ValueError("Expected a unit quaternion")
        if self.actor is not None and cmd[0] > 1.0:
            raise ValueError("Latent Trot was trained up to 1.0 m/s")
        w, x, y, z = quat
        gravity = [2 * (w*y - x*z), -2 * (w*x + y*z), 2 * (x*x + y*y) - 1]
        obs = np.concatenate([gyro * 0.25, gravity, cmd * [2, 2, 0.25],
                              q - self.q0, dq * 0.05, self.last_action]).astype(np.float32)
        if self.history is None:
            self.history = np.repeat(obs[None], self.horizon, axis=0)
        else:
            self.history = np.concatenate([self.history[1:], obs[None]])
        hist = self.history[None]
        # The deployment switches to ordinary DP during the low-speed ramp.
        if self.actor is not None and cmd[0] >= 0.2 - 1e-9:
            noise = self.actor.run(["w"], {"obs_hist": hist})[0]
        else:
            noise = self.rng.standard_normal(self.w_shape).astype(np.float32)
        if not np.isfinite(noise).all():
            raise FloatingPointError("Non-finite diffusion input")
        inputs = {"obs_hist": hist, "w": noise, "gait": TROT[None], "gait_mask": MASK}
        chunk = self.dp.run(["action_chunk"], inputs)[0]
        if not np.isfinite(chunk).all():
            raise FloatingPointError("Non-finite action chunk")
        self.last_action = np.clip(chunk[0, 0], -self.clip, self.clip)
        return self.q0 + self.scale * self.last_action


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run one offline Trot step from the default pose.")
    parser.add_argument("mode", choices=("base", "latent"), help="Base DP or Latent PPO")
    parser.add_argument("--vx", type=float, default=0.3, help="Forward command in m/s (default 0.3)")
    args = parser.parse_args()
    if not 0.2 <= args.vx <= 1.0:
        parser.error("Use 0.2 <= --vx <= 1.0 m/s to compare both policies in the trained range.")

    policy = TrotPolicy(args.mode, seed=0)
    target = policy.step(gyro=np.zeros(3), quat=[1, 0, 0, 0], q=policy.q0,
                         dq=np.zeros(12), cmd=[args.vx, 0, 0])
    print(f"{args.mode}  vx={args.vx:g} m/s  q_ref (rad) = {target.round(5)}")


if __name__ == "__main__":
    main()
