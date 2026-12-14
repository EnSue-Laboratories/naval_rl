#!/usr/bin/env python
"""Model war training clock (MODEL_WAR_SPEC.md section 4).

    python scripts/modelwar_clock.py start    # right before the first training step
    python scripts/modelwar_clock.py status   # time left
    python scripts/modelwar_clock.py freeze   # after the deadline: record the frozen weights
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLOCK = ROOT / "TRAINING_CLOCK.json"
BUDGET_S = 2 * 3600


def fmt(t):
    return time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(t))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "start":
        if CLOCK.exists():
            print("clock already started:", CLOCK.read_text())
            return
        now = time.time()
        d = {"start": now, "deadline": now + BUDGET_S,
             "start_local": fmt(now), "deadline_local": fmt(now + BUDGET_S)}
        CLOCK.write_text(json.dumps(d, indent=1))
        print("started:", d["start_local"], "deadline:", d["deadline_local"])
    elif cmd == "status":
        if not CLOCK.exists():
            print("clock not started")
            return
        d = json.loads(CLOCK.read_text())
        left = d["deadline"] - time.time()
        print(f"start {d['start_local']}  deadline {d['deadline_local']}  "
              f"left {left / 60:.1f} min" + ("  (PAST DEADLINE)" if left < 0 else ""))
    elif cmd == "freeze":
        d = json.loads(CLOCK.read_text())
        files = {}
        for p in sorted((ROOT / "models").rglob("*")):
            if p.is_file():
                files[str(p.relative_to(ROOT))] = {
                    "mtime_local": fmt(p.stat().st_mtime),
                    "before_deadline": p.stat().st_mtime <= d["deadline"],
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16]}
        d["frozen_at"] = fmt(time.time())
        d["files"] = files
        CLOCK.write_text(json.dumps(d, indent=1, ensure_ascii=False))
        print(json.dumps(files, indent=1))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
