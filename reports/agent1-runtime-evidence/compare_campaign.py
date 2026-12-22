#!/usr/bin/env python3
import pathlib,json,collections,sys
D=pathlib.Path(__file__).resolve().parent
old,new,tier=sys.argv[1:4]
tasks=json.loads((D/'tasks.json').read_text())
keys={(r['file'],r['scenario']) for r in tasks}
def load(mode):
 f=D/f'{mode}-{tier}.jsonl'
 summary=json.loads((D/f'{mode}-{tier}-summary.json').read_text())
 assert summary['complete']
 rows=list(map(json.loads,f.open()))
 data={(r['file'],r['scenario']):r for r in rows}
 assert len(rows)==len(data)==len(keys) and data.keys()==keys
 return data,summary
a,sa=load(old);b,sb=load(new)
trans=collections.Counter();group=collections.defaultdict(collections.Counter);losses=[];gains=[]
for k in sorted(keys):
 for field in ('source_sha256','compiled_sha256','header_sha256'):
  assert a[k].get(field)==b[k].get(field),(k,field)
 tr=a[k]['status']+' -> '+b[k]['status'];trans[tr]+=1;group[a[k]['group']][tr]+=1
 if a[k]['status']=='pass' and b[k]['status']!='pass':losses.append(k)
 if a[k]['status']!='pass' and b[k]['status']=='pass':gains.append(k)
result=dict(old=sa,new=sb,transitions=dict(trans),groups={g:dict(c) for g,c in group.items()},losses=losses,gains=gains)
(D/f'compare-{old}-{new}-{tier}.json').write_text(json.dumps(result,indent=2))
print(json.dumps(dict(old=sa['counts'],new=sb['counts'],transitions=dict(trans),losses=losses,groups={g:dict(c) for g,c in group.items()}),indent=2))
