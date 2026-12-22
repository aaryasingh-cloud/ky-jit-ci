"""Interleaved VM-only microbenchmarks with correctness and CPU-time checks."""
import pathlib,subprocess,time,resource,statistics,sys,json,hashlib
d=pathlib.Path(__file__).resolve().parent
names=sys.argv[1:3]
reps=int(sys.argv[3]) if len(sys.argv)>3 else 5
assert len(names)==2 and len(set(names))==2 and 1<=reps<=15
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
hashes={n:digest(d/n) for n in names}
results={}
for f,expected in [('runtime-perf-r16.js','400000'),('dense-perf-r16.js','19999900000')]:
 runs={n:[] for n in names}
 for i in range(reps):
  for n in names if i%2==0 else reversed(names):
   b=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.monotonic()
   p=subprocess.run([str(d/n),'--tier=vm-only',str(d/f)],capture_output=True,text=True,timeout=30)
   wall=(time.monotonic()-t)*1000
   a=resource.getrusage(resource.RUSAGE_CHILDREN)
   cpu=((a.ru_utime-b.ru_utime)+(a.ru_stime-b.ru_stime))*1000
   assert p.returncode==0 and p.stdout.strip()==expected,p.stderr
   assert p.stderr.splitlines().count('JX-TIER-ENTER: vm')==1 and p.stderr.splitlines().count('JX-TIER: vm')==1 and 'JX-BACKEND:' not in p.stderr
   runs[n].append(dict(wall_ms=wall,cpu_ms=cpu))
 med={n:{k:statistics.median(x[k] for x in v) for k in ('wall_ms','cpu_ms')} for n,v in runs.items()}
 results[f]=dict(runs=runs,median=med,change_pct={k:(med[names[1]][k]/med[names[0]][k]-1)*100 for k in ('wall_ms','cpu_ms')})
 print(f,json.dumps(results[f]['median']),results[f]['change_pct'],flush=True)
assert hashes=={n:digest(d/n) for n in names}
out=d/('paired-'+names[0]+'-'+names[1]+'.json')
out.write_text(json.dumps(dict(hashes=hashes,results=results,repetitions=reps),indent=2))
