import rebuild_campaign as c
import json, pathlib, re, sys, collections
d=c.D;t=c.t;orig=t.run
binary=d/sys.argv[1]
def wrapped(binary,args,timeout,work):
 r=orig(binary,['--tier=vm-only',*args],timeout,work)
 r['tier_evidence']={k:re.findall(pattern,r['stderr'],re.M) for k,pattern in [('enter',r'^JX-TIER-ENTER: (\w+)\s*$'),('done',r'^JX-TIER: (\w+)\s*$'),('backend',r'^JX-BACKEND: ([^\r\n]+)$')]}
 return r
t.run=wrapped
old={(r['file'],r['scenario']):r for r in map(json.loads,(d/'round17-vm-only.jsonl').open())}
diff=json.loads((d/'compare-round17-round18-vm-only.json').read_text())
keys=diff['losses']+diff['gains'] if '--all' in sys.argv else diff['losses']
work=d/(binary.name+'-selected-work');work.mkdir(exist_ok=True)
out=[]
for key in keys:
 z=t.assess(tuple(key),c.ROOT,binary,5,work)
 assert all(old[tuple(key)].get(k)==z.get(k) for k in ('source_sha256','compiled_sha256','header_sha256'))
 if z['status']=='pass':
  for phase in ('execution','witness'):
   ev=z.get(phase,{}).get('tier_evidence',{})
   if ev.get('enter')!=['vm'] or ev.get('done')!=['vm'] or ev.get('backend'):
    z['status']='unverified';z['reason']='missing_tier_evidence'
 print(z['file'],z['scenario'],z['status'],flush=True);out.append(z)
(d/(binary.name+'-selected.json')).write_text(json.dumps(out,indent=2))
print('binary',t.digest(binary),'results',dict(collections.Counter(r['status'] for r in out)))
