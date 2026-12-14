#!/bin/bash
# referee: run in the referee repo (naval_recover/final) after both sides froze
cd "$(dirname "$0")/.."
P=${PY:-.venv/bin/python}
R=${OUT:-duel/results}; mkdir -p $R
export OMP_NUM_THREADS=1
$P scripts/duel_match.py --sub duelists/claude_sub.py --bb duelists/astra_bb.py --seeds 8 --seed-base 80000 --jobs 4 --json $R/roundA.json --record $R/repA --names "Claude (Opus) 猫猫号,Astra (GPT-6.3) 狗子号" > $R/roundA.txt 2>&1
$P scripts/duel_match.py --sub duelists/astra_sub.py --bb duelists/claude_bb.py --seeds 8 --seed-base 80000 --jobs 4 --json $R/roundB.json --record $R/repB --names "Astra (GPT-6.3) 猫猫号,Claude (Opus) 狗子号" > $R/roundB.txt 2>&1
for s in claude astra; do
  $P scripts/duel_match.py --sub duelists/${s}_sub.py --bb ckpt:$HOME/dev/naval_models/battleship_iter_0070.pt --seeds 8 --seed-base 80000 --jobs 4 --json $R/ref_${s}_sub_vs_bb70.json > $R/ref_${s}_sub_vs_bb70.txt 2>&1
  $P scripts/duel_match.py --sub ckpt:$HOME/dev/naval_models/submarine_iter_0040.pt --bb duelists/${s}_bb.py --seeds 8 --seed-base 80000 --jobs 4 --json $R/ref_sub40_vs_${s}_bb.json > $R/ref_sub40_vs_${s}_bb.txt 2>&1
  $P scripts/duel_match.py --sub scripted --bb duelists/${s}_bb.py --seeds 8 --seed-base 80000 --jobs 4 --json $R/ref_scripted_vs_${s}_bb.json > $R/ref_scripted_vs_${s}_bb.txt 2>&1
done
tail -n1 $R/*.txt
