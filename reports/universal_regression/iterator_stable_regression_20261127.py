"""Check all four upstream iterator regressions on the stable binary and
compare actual guard execution to JSC; sample reference-tier throughput.
"""
import pathlib,sys,json,tempfile,subprocess,statistics,hashlib
P=pathlib.Path;M=P('/mnt/temp');U=M/'jx-universal-matrix-20261126';S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')];import sandbox,runner as r,vendor
D=P(sys.argv[1]);D.mkdir();W=D/'work';W.mkdir();old=P(sys.argv[2]);new=P(sys.argv[3]);root=sandbox.EXT/'javascriptcore/JSTests/stress';R=vendor.S/'jsc';assert sandbox.available();pins={str(b):r.sha(b) for b in (old,new)};transform=P(__file__).with_name('jsc_assertion_projection_20261127.cjs');results=[]
def jx(b,p,w):
 e=w/'ev.json';e.unlink(missing_ok=True);q=sandbox.proc([b,'--source',p,'--evidence',e],w,20);v=json.loads(e.read_text()) if r.clean(q) and e.exists() else None;return q,v
for name in ('array-from-map-iterator-symbol-iterator-override.js','array-from-set-iterator-symbol-iterator-override.js','invalidate-array-iterator-prototype-next.js','iterators-shape.js'):
 p=root/name;t=json.loads(subprocess.run(['node',str(transform)],input=json.dumps(dict(path=str(p),id=r.sha(p)[:16]))+'\n',text=True,stdout=subprocess.PIPE,check=True).stdout);assert t['guards']>0
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);ip=r.write(w/'instrumented.js',t['source']);n=sandbox.proc([R,'--useJIT=false',p],w,15);ni=sandbox.proc([R,'--useJIT=false',ip],w,15);o,oe=jx(old,p,w);j,e=jx(new,p,w);ji,ei=jx(new,ip,w);lines=ni['stdout'].splitlines();marker=t['marker'];assert lines[-1].startswith(marker);count=int(lines[-1][len(marker):]);ok=all(r.clean(x) for x in (n,ni,j,ji)) and r.native_verdict(e)[0]=='observed_pass' and r.native_verdict(ei)[0]=='observed_pass' and count>0 and j['stdout']==n['stdout'] and ji['stdout']==ni['stdout'];results.append(dict(file=name,verified=ok,checks=count,old_evidence=oe,old_process=o,new_evidence=e,new_process=j,new_instrumented=ji,native=n,native_instrumented=ni));print(name,'PASS' if ok else 'FAIL','checks',count,flush=True)
(D/'targeted.json').write_text(json.dumps(results,indent=2));assert all(x['verified'] for x in results)
# Small, paired microbenchmarks, correctness checksums included. Wall times
# include startup and are reference-tier only; not a production speed gate.
probes={'array_forof':'let a=Array.from({length:2000},(_,i)=>i);let s=0;for(let j=0;j<30;j++)for(let x of a)s+=x;print(s);','array_from':'let a=Array.from({length:500},(_,i)=>i);let s=0;for(let j=0;j<40;j++){let b=Array.from(a);s+=b[499];}print(s);','map_set':'let m=new Map(),s=new Set();for(let i=0;i<500;i++){m.set(i,i*2);s.add(i);}let z=0;for(let j=0;j<20;j++){let a=Array.from(m.values());let b=Array.from(s.values());z+=a[499]+b[499];}print(z);'};timings={}
for name,code in probes.items():
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);p=r.write(w/'probe.js',code);n=sandbox.proc([R,'--useJIT=false',p],w,20);assert r.clean(n);rows=[]
  for i in range(5):
   for b in ((old,new) if i%2==0 else (new,old)):
    q,e=jx(b,p,w);assert r.clean(q) and r.native_verdict(e)[0]=='observed_pass' and q['stdout']==n['stdout'],(name,b,q,e,n);rows.append(dict(pair=i,binary=str(b),ms=q['ms'],stdout=q['stdout']))
  a=[x['ms'] for x in rows if x['binary']==str(old)];b=[x['ms'] for x in rows if x['binary']==str(new)];ratio=statistics.median(a)/statistics.median(b);timings[name]=dict(old_median_ms=statistics.median(a),new_median_ms=statistics.median(b),speedup=ratio,rows=rows);print(name,timings[name]['old_median_ms'],timings[name]['new_median_ms'],ratio,flush=True)
assert all(r.sha(P(b))==h for b,h in pins.items());(D/'timings.json').write_text(json.dumps(timings,indent=2))
