#!/bin/zsh
N=/private/tmp/claude-501/-Users-iine-dev-imessage-bluebubbles/5ec00b5f-f6de-47fe-873e-abfc104fd1ab/scratchpad/naval
cd $N
until grep -q PHASE_B_DONE run_bbv2b.out 2>/dev/null; do sleep 30; done
B=$(ls -t naval_close/train/checkpoints/bbv2b/battleship_final*.pt naval_close/train/checkpoints/bbv2b/*final*battleship*.pt 2>/dev/null | head -1)
[ -z "$B" ] && B=$(ls -t naval_close/train/checkpoints/bbv2b/battleship_*.pt | head -1)
cp $B naval_sc/models/battleship_v2b.pt
echo "phase B ckpt: $B"
./bbv2_eval.sh $N/naval_close $N/naval_sc/models/battleship_v2a.pt $N/bbv2ev/after_v2a
./bbv2_eval.sh $N/naval_close $N/naval_sc/models/battleship_v2b.pt $N/bbv2ev/after_v2b
cd naval_close
U=(~/.local/bin/uv run -q --with numpy --with gymnasium --with pettingzoo --with torch python)
for t in v2a v2b; do
  $U scripts/fleet_eval.py --tag skiff_$t --fleet battleship=$N/naval_sc/models/battleship_$t.pt supply=scripted supply=scripted --pirates --skiffs 12 --waves 10 --wave-size 16 --matches 8 --timeout 1500 --record --replays-dir $N/rep_skiff_$t --out $N/bbv2ev/after_$t/skiff.json > $N/bbv2ev/after_$t/skiff.txt 2>&1
done
echo EVALS_DONE
