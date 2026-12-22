#!/usr/bin/env python3
"""Mixed accepted checkpoint ledger, exact disjoint scenario deltas.
Rejected experimental wave28 and release21 runs are not accepted snapshots.
This is not a single executable full regression result.
"""
import glob,json,re
r={}
for p in sorted(glob.glob('/tmp/jx-next7k-wave*-stats.json'),key=lambda p:int(re.search(r'wave(\d+)',p)[1])):
 if 'wave28-' in p:continue
 for k,v in json.load(open(p))['results'].items():
  if v['valid']:r[k]=(p,v)
g=sum(v['gained'] for p,v in r.values());l=sum(v['regressed'] for p,v in r.values())
old=set(map(tuple,json.load(open('/tmp/jx-next5000-gate-stats.json'))['results']['core']['failed_ids']));new=set(map(tuple,r['core'][1]['failed_ids']))
def part(s):return ('RegExp-generated' if '/property-escapes/generated/' in s else 'RegExp-other') if s.startswith('built-ins/RegExp/') else s.split('/')[1]
for k,v in json.load(open('/tmp/jx-next7k-p23-core-partitions.json'))['results'].items():
 if v['valid']:new={x for x in new if part(x[0])!=k}|set(map(tuple,v['failed_ids']))
for path in glob.glob('/tmp/jx-next7k-gen29-generated.json'):
 v=json.load(open(path));new=(new-set(map(tuple,v['observed_ids'])))|set(map(tuple,v['failed_ids']))
g+=len(old-new)-r['core'][1]['gained'];l+=len(new-old)-r['core'][1]['regressed']
old=set(map(tuple,json.load(open('/tmp/jx-next7k-expansion-base.json'))['language-class']['failed_ids']))
new=set(map(tuple,r['language-class'][1]['failed_ids']))
for path in glob.glob('/tmp/jx-next7k-class29-classfields.json')+glob.glob('/tmp/jx-next7k-params29-classparams.json'):
 v=json.load(open(path));new=(new-set(map(tuple,v['observed_ids'])))|set(map(tuple,v['failed_ids']))
g+=len(old-new)-r['language-class'][1]['gained'];l+=len(new-old)-r['language-class'][1]['regressed']
print(json.dumps(dict(gained=g,regressed=l,net=g-l,remaining=7000-g+l,groups=len(r))))
