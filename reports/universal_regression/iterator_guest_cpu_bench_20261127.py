"""Paired reference-tier CPU benchmark with checksum gates; not a JIT gate."""
import pathlib,sys,json,tempfile,resource,statistics,os
P=pathlib.Path;M=P('/mnt/temp');U=M/'jx-universal-matrix-20261126';S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')];import sandbox,runner as r,vendor
D=P(sys.argv[1]);D.mkdir();W=D/'work';W.mkdir();old=P(sys.argv[2]);new=P(sys.argv[3]);assert sandbox.available()
orig=sandbox.prefix
def bounded(wd,cmd,timeout):
 a=orig(wd,cmd,timeout)
 if P(str(cmd[0])).name=='jx-test262':a.insert(a.index('/usr/bin/prlimit')+1,'--as=3221225472'); a += ['/usr/bin/time','-f','JX_CPU:%U:%S']
 return a
sandbox.prefix=bounded
probes={'array_forof':'let a=Array.from({length:2000},(_,i)=>i);let s=0;for(let j=0;j<300;j++)for(let x of a)s+=x;print(s);','array_from':'let a=Array.from({length:500},(_,i)=>i);let s=0;for(let j=0;j<600;j++){let b=Array.from(a);s+=b[499];}print(s);','map_set':'let m=new Map(),s=new Set();for(let i=0;i<500;i++){m.set(i,i*2);s.add(i);}let z=0;for(let j=0;j<150;j++){let a=Array.from(m.values());let b=Array.from(s.values());z+=a[499]+b[499];}print(z);'}
def cpu():
 z=resource.getrusage(resource.RUSAGE_CHILDREN);return (z.ru_utime+z.ru_stime)*1000
results={};pins={str(b):r.sha(b) for b in (old,new)}
for name,code in probes.items():
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);p=r.write(w/'probe.js',code);ref=sandbox.proc([vendor.S/'jsc','--useJIT=false',p],w,30);assert r.clean(ref);rows=[]
  for i in range(5):
   for b in ((old,new) if i%2==0 else (new,old)):
    e=w/'ev.json';e.unlink(missing_ok=True);q=sandbox.proc([b,'--source',p,'--evidence',e],w,30);mark=[x for x in q['stderr'].splitlines() if x.startswith('JX_CPU:')];assert len(mark)==1,q;dt=sum(map(float,mark[0].split(':')[1:]))*1000;v=json.loads(e.read_text()) if e.exists() else None;assert r.clean(q) and r.native_verdict(v)[0]=='observed_pass' and q['stdout']==ref['stdout'],(name,b,q,v);rows.append(dict(pair=i,binary=str(b),cpu_ms=dt,wall_ms=q['ms'],stdout=q['stdout']))
  a=[x['cpu_ms'] for x in rows if x['binary']==str(old)];b=[x['cpu_ms'] for x in rows if x['binary']==str(new)];z=dict(old_median_cpu_ms=statistics.median(a),new_median_cpu_ms=statistics.median(b),paired_median_speedup=statistics.median(x/y for x,y in zip(a,b)),rows=rows,checksum=ref['stdout'].strip());results[name]=z;print(name,{k:v for k,v in z.items() if k!='rows'},flush=True);(D/'timings.json').write_text(json.dumps(results,indent=2))
assert all(r.sha(P(b))==h for b,h in pins.items())
