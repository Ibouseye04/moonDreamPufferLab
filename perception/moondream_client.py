import json
from pathlib import Path
from typing import Dict, Any
import random

from PIL import Image
import moondream as md

class MoondreamClient:
    """Moondream client with mock fallback and caching.
    - If use_moondream=False, returns synthetic outputs for rapid iteration.
    - If use_moondream=True and mode=='station', uses local Station via official SDK.
    Adjust prompts to return strict JSON for stability.
    """
    def __init__(self, use_moondream: bool = False, mode: str = "station",
                 base_url: str = "http://localhost:2020/v1", cache_dir: str = "./cache"):
        self.use_moondream = use_moondream
        self.mode = mode
        self.base_url = base_url.rstrip('/')
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        if self.use_moondream:
            if self.mode == "station":
                self._model = md.vl(endpoint=self.base_url)
            else:
                raise NotImplementedError("Cloud mode not wired in this scaffold.")

    def _cache_path(self, img_path: Path, op: str) -> Path:
        safe = Path(img_path).with_suffix("").name
        return self.cache_dir / f"{safe}.{op}.json"

    def _mock(self) -> Dict[str, Any]:
        types = ["bent_pins", "missing_pins", "scratch", "contamination", "none"]
        t = random.choices(types, weights=[0.22,0.15,0.28,0.2,0.15])[0]
        pts = [] if t == "none" else [{"x": random.random(), "y": random.random()} for _ in range(random.randint(1,2))]
        return {"type": t, "severity": 0.4 + 0.6*random.random() if t != "none" else 0.0,
                "points": pts, "conf": 0.6 + 0.4*random.random()}

    def describe_defects(self, img_path: Path) -> Dict[str, Any]:
        cp = self._cache_path(img_path, "desc")
        if cp.exists():
            return json.loads(cp.read_text())

        if not self.use_moondream:
            out = self._mock()
        else:
            image = Image.open(img_path)
            prompt = (
                "Identify any defects in this transistor. "
                "Return strict JSON: {type: one of [bent_pins, missing_pins, scratch, contamination, none], "
                "severity: number 0..1, points: [{x:0..1,y:0..1}], conf: 0..1}. "
                "No extra text."
            )
            raw = self._model.query(image, prompt).get("answer", "{}")
            try:
                out = json.loads(raw)
                # Basic validation
                if "type" not in out or "points" not in out:
                    raise ValueError("Malformed JSON")
            except Exception:
                out = {"type": "none", "severity": 0.0, "points": [], "conf": 0.0}

        cp.write_text(json.dumps(out))
        return out
