from __future__ import annotations
import os, sys, json
from typing import Tuple
from PIL import Image
import requests
import moondream as md

ENDPOINT = os.environ.get("MOONDREAM_ENDPOINT", "http://localhost:2020/v1")

def http_probe(endpoint: str) -> Tuple[bool, str]:
    # Try a lightweight health endpoint first; if none, expect 404 not fatal
    for path in ("/health", "/v1/health", "/"):
        url = endpoint.rstrip("/") + path
        try:
            r = requests.get(url, timeout=2)
            if r.status_code < 500:
                return True, f"HTTP ok: {url} -> {r.status_code}"
        except Exception as e:
            last = f"{url}: {e}"
    return False, f"HTTP probe failed (last): {last if 'last' in locals() else 'no attempt'}"

def sdk_probe(endpoint: str) -> Tuple[bool, str]:
    try:
        model = md.vl(endpoint=endpoint)
        img = Image.new("RGB", (1,1), color=(0,0,0))
        ans = model.query(img, "Say 'ok' only.")["answer"]
        if isinstance(ans, str) and len(ans) > 0:
            return True, f"SDK ok: got answer='{ans[:32]}...'"
        return False, "SDK got empty/invalid answer"
    except Exception as e:
        return False, f"SDK probe error: {repr(e)}"

if __name__ == "__main__":
    print(f"Checking Moondream Station at {ENDPOINT}")
    http_ok, http_msg = http_probe(ENDPOINT)
    print(http_msg)
    sdk_ok, sdk_msg = sdk_probe(ENDPOINT)
    print(sdk_msg)
    ok = http_ok or sdk_ok
    print("Moondream Station OK" if ok else "Moondream Station NOT reachable")
    sys.exit(0 if ok else 1)