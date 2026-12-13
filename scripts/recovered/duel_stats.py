"""Summarize a replay dir: results, length, CIWS, missiles, salvos, taunts."""
import sys, json, glob, collections
sys.path.insert(0, 'naval_sc/viewer'); import sfx
tot = collections.Counter(); res = collections.Counter(); L = []; per = []
for f in sorted(glob.glob(sys.argv[1] + '/*.json')):
    r = json.load(open(f)); ev = [e for t in r['ticks'] for e in t['events']]
    c = collections.Counter(e['type'] for e in ev)
    res[(r['result']['winner'], r['result']['reason'])] += 1; L.append(len(r['ticks']) * 0.1)
    for k in ('fire', 'ciws_fire', 'ciws_kill', 'missile_launch', 'missile_hit', 'intercept_kill', 'torpedo_launch', 'torpedo_hit'):
        tot[k] += c[k]
    lines = collections.Counter(k for _, _, k in sfx.voice_schedule(r))
    for k in ('taunt_hit', 'nice_try', 'just_scratch', 'gg_easy'):
        tot['line_' + k] += lines[k]
    # largest salvo (missiles launched in a burst by one side)
    sal = collections.Counter(); best = 0
    for t in r['ticks']:
        for e in t['events']:
            if e['type'] == 'missile_launch': sal[e['agent']] += 1
    per.append((f.split('/')[-1], r['result']['winner'], round(len(r['ticks']) * 0.1, 1), c['missile_launch'], c['ciws_fire'], c['ciws_kill'], lines['gg_easy'], lines['taunt_hit'] + lines['nice_try'] + lines['just_scratch']))
print('results', dict(res)); print('avg length %.1fs' % (sum(L) / len(L)), 'n', len(L))
print(dict(tot))
for p in per: print(*p)
