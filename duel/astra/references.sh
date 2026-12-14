#!/bin/sh
# Official, unmodified harness. Run only during the training window.
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=2
check_time() {
    .venv/bin/python -c 'import json,time,sys; sys.exit(int(time.time()+75>json.load(open("DUEL_CLOCK.json"))["deadline"]))'
}
test_match() {
    check_time
    .venv/bin/python scripts/duel_match.py --sub "$1" --bb "$2" --seeds "$3" --seed-base "$4" --jobs 1 --json "runs/$5.json" > "runs/$5.log"
    tail -n 1 "runs/$5.log"
}
sub=duelists/astra_sub.py
bb=duelists/astra_bb.py
case "$1" in
  bb)
    test_match ckpt:start_ckpts/submarine_iter_0040.pt "$bb" 32 365300 bb40
    test_match scripted "$bb" 32 445300 bbscript
    ;;
  sub)
    test_match "$sub" ckpt:start_ckpts/battleship_iter_0070.pt 32 379400 sub70
    ;;
  self)
    test_match "$sub" "$bb" 16 525650 self
    ;;
esac
