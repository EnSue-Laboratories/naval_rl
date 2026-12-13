#!/bin/zsh
cd /private/tmp/claude-501/-Users-iine-dev-imessage-bluebubbles/5ec00b5f-f6de-47fe-873e-abfc104fd1ab/scratchpad/naval/naval_close
while [ ! -f train/checkpoints/bbv2a/final.pt ] || pgrep -f "name bbv2a" >/dev/null; do sleep 15; done
cp train/checkpoints/bbv2a/final.pt ../naval_sc/models/battleship_v2a.pt
U="$HOME/.local/bin/uv run -q --with numpy --with gymnasium --with pettingzoo --with torch python"
${=U} train/train_fleet.py --name bbv2b --iters 300 --n-envs 8 --steps 256 \
  --fleet battleship supply supply \
  --init battleship=train/checkpoints/bbv2a/final.pt \
  --scripted supply --opp ../naval_sc/models/goz3.pt \
  --pirate-mix 0.5 --skiffs 12 --wave-size 16 --waves 4 --sub-mix 0.2 \
  --lr 2e-4 --ent 0.003 --critic-warmup 3 --save-every 25 > ../train_bbv2b.log 2>&1
echo "PHASE_B_DONE exit=$?"
