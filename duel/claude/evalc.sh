#!/bin/bash
# usage: evalc.sh sub|bb CKPT  -> one line per reference opponent (8 matches each)
cd "$(dirname "$0")/.."
k=$1; c=$2
if [ "$k" = sub ]; then
  for o in start_ckpts/battleship_iter_0070.pt runs/opp_bb138.pt $(ls runs/cbb2/iter_*.pt | tail -1); do
    echo "$(basename $c) vs $o: $(OMP_NUM_THREADS=1 .venv/bin/python scripts/duel_match.py --sub ckpt:$c --bb ckpt:$o --seeds 4 --seed-base 7000 --jobs 1 | tail -1)"
  done
else
  for o in ckpt:runs/kite/bc.pt ckpt:start_ckpts/submarine_iter_0040.pt scripted ckpt:$(ls runs/csub5/iter_*.pt | tail -1); do
    echo "$(basename $c) vs $o: $(OMP_NUM_THREADS=1 .venv/bin/python scripts/duel_match.py --sub $o --bb ckpt:$c --seeds 4 --seed-base 7000 --jobs 1 | tail -1)"
  done
fi
