"""CPU-only check of the lane one-hot in the observation (MuJoCo toy env, no Isaac)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
pytest.importorskip("mujoco")
from envs.mujoco_quad_env import LANES, MujocoQuadEnv  # noqa: E402


def _env():
    return MujocoQuadEnv()


@pytest.mark.parametrize("lane", LANES)
def test_lane_one_hot_by_name(lane):
    env = _env()
    obs, info = env.reset(seed=0, options={"lane": lane})
    onehot = obs[-len(LANES):]
    assert info["lane"] == lane
    assert onehot.sum() == 1.0
    assert onehot[LANES.index(lane)] == 1.0


def test_lane_index_wraps_and_obs_size():
    env = _env()
    obs, info = env.reset(seed=0, options={"lane": len(LANES) + 1})
    assert info["lane"] == LANES[1]
    assert obs.shape == env.observation_space.shape
    assert len(LANES) == 6


def test_random_lane_is_valid_and_seeded():
    a, b = _env(), _env()
    _, ia = a.reset(seed=3)
    _, ib = b.reset(seed=3)
    assert ia["lane"] in LANES and ia["lane"] == ib["lane"]


def test_step_reward_finite():
    env = _env()
    env.reset(seed=0, options={"lane": "flat"})
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert np.isfinite(r) and np.all(np.isfinite(obs))
