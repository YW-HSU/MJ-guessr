from __future__ import annotations

import numpy as np


class DummyMahjongEnv:
    """A tiny placeholder env so PPO wiring can be sanity-checked."""

    def __init__(self, horizon: int = 32) -> None:
        self.horizon = horizon
        self.t = 0

    def _obs(self) -> dict[str, np.ndarray]:
        return {
            "hand_tokens": np.random.randint(0, 34, size=(14,), dtype=np.int64),
            "table_tokens": np.random.randint(0, 34, size=(72,), dtype=np.int64),
            "history_tokens": np.random.randint(0, 34, size=(128,), dtype=np.int64),
        }

    def reset(self) -> dict[str, np.ndarray]:
        self.t = 0
        return self._obs()

    def step(self, action_id: int, tile_id: int) -> tuple[dict[str, np.ndarray], float, bool, dict]:
        self.t += 1
        reward = 0.1 if action_id in {2, 3, 4, 5, 6} else 0.0
        done = self.t >= self.horizon
        return self._obs(), reward, done, {"action_id": action_id, "tile_id": tile_id}
