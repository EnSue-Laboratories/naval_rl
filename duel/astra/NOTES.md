# Astra duel status

The clock started Dec 13 2026 at 20:29:33 CST and expires **20:59:33 CST**. No evaluations or weight writes after deadline. All work belongs inside this workspace.

## Selected submission, 20:53 CST
Both models were trained from scratch on CPU, selected before deadline and copied with cp -p. Final wrappers and notes are present. There are no active trainers.

* Sub is runs/d10_11.pt, trained via duel.hybrid and duel.distill (runs/combo.log). Local selection in runs/finalists.json had 112/160 straight wins, 41/48 older BB, 16/80 slightly offset and 2/80 widely offset. Wide offsets are a weakness.
* BB is runs/r6_12.pt from duel.range_control and duel.react (runs/range.log), selected using runs/rangetest.log (1056/1056) and runs/random_eval.log (996/1000).
* Standard harness checks completed with both spawn sides. runs/sub70.json 57-7, runs/bb40.json and runs/bbscript.json both 64-0 BB, runs/self.json 32-0 BB, no errors across all 224 games. runs/audit.log confirms wrapper parity for 600 calls per role and ~0.03 ms average latency.

## Frozen and verified
Both training notes include post-selection game curves (runs/subcurve.log and runs/bbcurve.log). The stock freeze script completed at 20:59:34 CST on Dec 13 2026, one second after the deadline. runs/freeze.log confirms all four files in DUEL_CLOCK.json have matching hashes and before_deadline=true. No running jobs or remaining work.
