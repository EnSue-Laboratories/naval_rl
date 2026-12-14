"""Wait for the binding clock, freeze via the stock script, verify the manifest."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

clock=Path('DUEL_CLOCK.json')
deadline=json.loads(clock.read_text())['deadline']
pairs={'sub':'d10_11','bb':'r6_12'}
for role,src in pairs.items():
    dest=Path(f'models/astra_{role}/policy.pt')
    origin=Path(f'runs/{src}.pt')
    assert dest.read_bytes()==origin.read_bytes()
    assert dest.stat().st_mtime_ns==origin.stat().st_mtime_ns
    assert dest.stat().st_mtime<deadline
    print('Verified copy',dest,flush=True)
while time.time()<=deadline+1:
    remaining=deadline+1.1-time.time()
    print('Waiting for deadline',round(remaining,1),'seconds left',flush=True)
    time.sleep(min(remaining,30))
subprocess.run([sys.executable,'scripts/duel_clock.py','freeze'],check=True)
d=json.loads(clock.read_text())
assert set(d['files'])=={f'models/astra_{r}/{f}' for r in pairs for f in ['policy.pt','TRAINING.md']}
for name,info in d['files'].items():
    assert info['before_deadline']
    assert info['sha256']==hashlib.sha256(Path(name).read_bytes()).hexdigest()[:16]
print('Freeze verified',d['frozen_at'],flush=True)
