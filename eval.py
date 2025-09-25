import argparse
from pathlib import Path
import yaml
import numpy as np
import pufferlib as puffer
from pufferlib.vector import SerialGym

from scripts.prepare_mvtec import index_transistor
from perception.moondream_client import MoondreamClient
from envs.transistor_env import TransistorEnv

def load_cfg(p):
    with open(p, "r") as f:
        return yaml.safe_load(f)

def make_env(cfg, dataset_index):
    md = MoondreamClient(use_moondream=cfg.get("use_moondream", False),
                         mode=cfg.get("moondream_mode","station"),
                         base_url=cfg.get("moondream_url","http://localhost:9099"),
                         cache_dir=cfg.get("cache_dir","./cache"))
    return TransistorEnv(md, dataset_index, cfg)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--episodes", type=int, default=6)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    ds = index_transistor(Path(cfg.get("dataset_root","./data")))
    ds = {
        "base": Path(ds["base"]),
        "train": [Path(p) for p in ds["train"]],
        "test": [Path(p) for p in ds["test"]],
        "masks": [Path(p) for p in ds["masks"]],
    }

    env = make_env(cfg, ds)
    venv = SerialGym([lambda: env])
    algo = puffer.algorithms.ppo.make(envs=venv, policy_kwargs=dict(hidden_size=cfg.get("hidden_size",128)))
    # If you saved a model, you could load it here (API may vary by pufferlib release)
    # algo.load(Path("artifacts")/"ppo_transistor.pt")

    def evaluate(env, episodes=6, max_steps=6):
        returns = []
        for _ in range(episodes):
            obs, _ = env.reset()
            ret = 0.0
            for _ in range(max_steps):
                action, _, _ = algo.agent.predict(obs[None, :], deterministic=True)
                obs, r, term, trunc, _ = env.step(int(action))
                ret += r
                if term or trunc:
                    break
            returns.append(ret)
        return float(np.mean(returns)), float(np.std(returns))

    mean_ret, std_ret = evaluate(env, episodes=args.episodes, max_steps=cfg.get("max_steps",6))
    print(f"Eval return: {mean_ret:.3f} ± {std_ret:.3f}")
