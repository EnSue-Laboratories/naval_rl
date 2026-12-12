#!/bin/zsh
U=(~/.local/bin/uv run -q --with numpy --with gymnasium --with pettingzoo --with torch python)
M=$PWD/naval_sc/models; O=$PWD/pirdemo; cd naval_bbv1
F=(battleship=$M/fleet3s_battleship.pt cruiser=$M/fleet3s_cruiser.pt cruiser=$M/fleet3s_cruiser.pt supply=scripted supply=scripted)
$U scripts/fleet_eval.py --tag waves_sf --fleet $F submarine=$M/subfleet1.pt --pirates --waves 10 --matches 8 --out $O/waves_sf.json > $O/waves_sf.txt 2>&1
$U scripts/fleet_eval.py --tag esc_sf --fleet $F freighter=scripted submarine=$M/subfleet1.pt --pirates --escort --waves 10 --matches 8 --out $O/esc_sf.json > $O/esc_sf.txt 2>&1
$U scripts/fleet_eval.py --tag patrol_sf --fleet $F submarine=$M/subfleet1.pt --opp $M/goz3.pt --waves 4 --matches 8 --out $O/patrol_sf.json > $O/patrol_sf.txt 2>&1
$U scripts/fleet_eval.py --tag patrol_scr --fleet $F submarine=scripted --opp $M/goz3.pt --waves 4 --matches 8 --out $O/patrol_scr.json > $O/patrol_scr.txt 2>&1
echo done > $O/sf_done
