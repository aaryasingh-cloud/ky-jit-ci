#!/usr/bin/env python3
"""Latest observed scenario outcomes, relative to one completed full baseline.
This is a mixed-checkpoint ledger, NOT a consolidated full-suite pass count.
A newer tested scenario replaces an older outcome even if it returns to baseline.
"""
import json,pathlib as P,re,collections
root=P.Path('/home/azureuser/dataset/test262').resolve()
harness=P.Path('/tmp/jx-test262-official').resolve()
base=P.Path('/mnt/temp/jx-test262-round2-baseline-20261124')
summary=json.loads((base/'summary.json').read_text());assert summary['complete']
from functools import lru_cache
@lru_cache(maxsize=None)
def rel(file):return (harness/file).resolve().relative_to(root).as_posix()
def rows(p):
 for r in json.loads(p.read_text()):
  ident=(rel(r['file']),r['scenario'])
  stderr=r.get('rawResult',{}).get('stderr','') or ''
  passed=bool(r['result']['pass'] and not re.search(r'JX terminated by|Received unexpected signal|memory allocation of .* failed|out of memory|Cannot allocate memory|JX exited with code',stderr,re.I))
  yield ident,passed
before={}
for p in sorted(base.glob('[0-9]*.json')):
 for k,v in rows(p):assert k not in before;before[k]=v
assert len(before)==summary['counts']['executions'] and sum(before.values())==summary['counts']['passed']
after={};origins={}
for name in ['compare03','oom03','compare04','compare06-classes','compare06-core','yield06','modules10','compare11','modules12','wide12','modules13','compare14','modules15','compare15','compare16','full16','compare17','yield17','compare18','async18']:
 d=P.Path('/mnt/temp/jx-test262-round2-candidate16-20261124') if name=='full16' else P.Path('/mnt/temp/jx-round2-'+name+'-20261124')
 if not (d/'summary.json').exists():continue
 s=json.loads((d/'summary.json').read_text())
 m=json.loads((d/'manifest.json').read_text())
 if name=='full16':
  assert m['suite_sha256']==summary['meta']['suite_sha256'] and m['harness_sha256']==summary['meta']['harness_sha256']
  files=sorted(d.glob('[0-9]*.json'));s['executions']=s['counts']['executions']
 elif 'binaries' in m:
  assert m['binaries']['baseline']['sha256']==summary['meta']['binary_sha256']
  assert m['adapter_sha256']==summary['meta']['harness_sha256']
  files=sorted(d.glob('*-candidate.json'))
 else:
  assert m['baseline']['binary_sha256']==summary['meta']['binary_sha256'] and not m.get('host_bridge_only')
  assert m['candidate_adapter_sha256']==summary['meta']['harness_sha256']
  files=sorted(d.glob('[0-9]*.json'))
 current={}
 for p in files:
  for k,v in rows(p):
   assert k in before and k not in current;current[k]=v
 # A newly written raw shard may precede the summary update; only include
 # complete groups of rows, all are validated by the comparison runner.
 assert len(current)>=s['executions']
 after.update(current);origins.update({k:name for k in current})
 print(name,'coverage',len(current),'complete',s['complete'],'net relative full baseline',sum(v-before[k] for k,v in current.items()))
g=[k for k,v in after.items() if v and not before[k]]
r=[k for k,v in after.items() if not v and before[k]]
print('LATEST OBSERVED',len(after),'unique scenarios',len(g),'gained',len(r),'regressed','net',len(g)-len(r))
print('gain sources',dict(collections.Counter(origins[k] for k in g)))
print('regression sources',dict(collections.Counter(origins[k] for k in r)))
