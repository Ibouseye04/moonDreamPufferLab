import argparse
import json
from pathlib import Path

import numpy as np
import yaml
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
    return lambda: TransistorEnv(md, dataset_index, cfg)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    ds = index_transistor(Path(cfg.get("dataset_root","./data")))
    # Convert paths back to Path objects for env
    ds = {
        "base": Path(ds["base"]),
        "train": [Path(p) for p in ds["train"]],
        "test": [Path(p) for p in ds["test"]],
        "masks": [Path(p) for p in ds["masks"]],
    }

    env_fn = make_env(cfg, ds)
    venv = SerialGym([env_fn])
    algo = puffer.algorithms.ppo.make(envs=venv, policy_kwargs=dict(hidden_size=cfg.get("hidden_size",128)))
    algo.train(total_timesteps=cfg.get("total_timesteps", 200_000))
    Path("artifacts").mkdir(exist_ok=True)
    algo.save(Path("artifacts")/"ppo_transistor.pt")
    print("✅ Training complete. Model saved to artifacts/ppo_transistor.pt")
