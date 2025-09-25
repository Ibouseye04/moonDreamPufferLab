import gymnasium as gym
import numpy as np
class TransistorEnv(gym.Env):
    def __init__(self, md, dataset, config):
        self.md = md
        self.dataset = dataset
        self.config = config
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self._obs_dim(),), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(config["n_actions"])
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sample = self.dataset.sample()  # image + mask + meta        self.step_id = 0        obs = self._encode_obs(self.sample, step=self.step_id)
        return obs, {}
    def step(self, action):
        self.step_id += 1        reward, terminated = self._apply(action, self.sample)
        obs = self._encode_obs(self.sample, step=self.step_id)
        truncated = self.step_id >= self.config["max_steps"]
        return obs, reward, terminated, truncated, {}
    # implement: _encode_obs, _apply, _iou