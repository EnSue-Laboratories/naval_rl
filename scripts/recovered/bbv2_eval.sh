#!/bin/zsh
# usage: bbv2_eval.sh ROOT BB_CKPT OUTDIR
ROOT=$1; BB=$2; OUT=$3; mkdir -p $OUT
U=(~/.local/bin/uv run -q --with numpy --with gymnasium --with pettingzoo --with torch python)
M=$PWD/naval_sc/models
cd $ROOT
for g in 400 800; do
  $U scripts/class_matrix.py --gap $g --seeds 8 --jobs 4 --rows battleship --json $OUT/xrow_$g.json \
    --captain patrol=$M/x7_patrol.pt@goz supply=$M/x7_supply.pt cruiser=$M/x7_cruiser.pt \
      battleship=$BB destroyer=$M/x7_destroyer.pt steam=scripted submarine=$M/x7_submarine.pt > $OUT/xrow_$g.txt 2>&1
  $U scripts/class_matrix.py --gap $g --seeds 8 --jobs 4 --rows battleship --json $OUT/xsub_$g.json \
    --captain battleship=$BB submarine=scripted > $OUT/xsub_$g.txt 2>&1
done
$U scripts/fleet_battle.py --fleet battleship=$BB --attackers patrol=$M/goz3.pt:goz --wave-size 40 --waves 1 --matches 8 --json $OUT/once40.json > $OUT/once40.txt 2>&1
$U scripts/fleet_battle.py --fleet battleship=$BB --attackers patrol=$M/goz3.pt:goz --wave-size 10 --waves 4 --matches 8 --json $OUT/w4x10.json > $OUT/w4x10.txt 2>&1
$U scripts/fleet_battle.py --fleet battleship=$BB --attackers patrol=$M/goz3.pt:goz --wave-size 10 --waves 10 --matches 8 --timeout 1500 --json $OUT/w10x10.json > $OUT/w10x10.txt 2>&1
$U scripts/fleet_eval.py --tag bbpir --fleet battleship=$BB supply=scripted supply=scripted --pirates --waves 10 --wave-size 10 --matches 8 --timeout 1500 --out $OUT/pir100.json > $OUT/pir100.txt 2>&1
echo ALLDONE > $OUT/done
