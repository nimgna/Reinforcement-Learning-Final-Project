"""Compare the first Trot command with reference outputs from the PyTorch models."""

import numpy as np

from policy import TrotPolicy

# Fixed synthetic observation, forward command 0.6 m/s and RNG seed 0.
EXPECTED = {
    "base": [
        0.124168, 0.821203, -1.106438, -0.008170, 0.868973, -1.331010,
        0.028375, 0.876212, -1.435919, -0.133635, 0.751895, -1.120688,
    ],
    "latent": [
        -0.082028, 1.129688, -1.503013, -0.173201, 0.890246, -0.745656,
        0.086589, 0.774960, -0.638807, 0.064422, 0.803911, -1.439655,
    ],
}


def main():
    for mode, expected in EXPECTED.items():
        policy = TrotPolicy(mode, seed=0)
        target = policy.step(gyro=np.zeros(3), quat=[1, 0, 0, 0], q=policy.q0,
                             dq=np.zeros(12), cmd=[0.6, 0, 0])
        np.testing.assert_allclose(target, expected, atol=1e-4, rtol=0, equal_nan=False)
        print(f"{mode:6} PASS  q_ref (rad) = {target.round(5)}")


if __name__ == "__main__":
    main()
