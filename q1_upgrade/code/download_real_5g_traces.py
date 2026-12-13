#!/usr/bin/env python3
"""Download and SHA-256 verify the public Irish 5G Production Dataset (Raca et al., ACM MMSys 2020)."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
REAL_TRACES_DIR = ROOT_DIR / "results" / "real_traces"
ZIP_PATH = REAL_TRACES_DIR / "5G-production-dataset.zip"
EXTRACT_DIR = REAL_TRACES_DIR / "ucc_5g_extracted"
SOURCE_URL = "https://raw.githubusercontent.com/uccmisl/5Gdataset/master/5G-production-dataset.zip"
EXPECTED_SHA256 = "abc729d696b5e0ba34a9c6ed35a851f2868d2b5071be5efb8a49691c23bb1a9b"


def main() -> None:
    REAL_TRACES_DIR.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "ORAN-Steering-Repro/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Unexpected HTTP status {resp.status} from {SOURCE_URL}")
            ZIP_PATH.write_bytes(resp.read())

    actual = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
    if actual != EXPECTED_SHA256:
        raise ValueError(f"SHA-256 mismatch: {actual} != {EXPECTED_SHA256}")

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)
    print(f"Verified {ZIP_PATH.name} (SHA-256 {actual}) and extracted to {EXTRACT_DIR}")


if __name__ == "__main__":
    main()
