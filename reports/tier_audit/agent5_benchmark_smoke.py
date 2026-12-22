#!/usr/bin/env python3
"""Non-release, checksum-gated cold-process performance smoke baseline."""
import argparse, hashlib, json, pathlib, random, shutil, statistics, subprocess, time
P=pathlib.Path
CASES={
 "startup":("print(42);","42"),
 "numeric":("var s=0;for(var i=0;i<10000;i++){s+=i%97;}print(s);",str(sum(i%97 for i in range(10000)))),
 "object":("var o={x:1},s=0;for(var i=0;i<2000;i++){o.x++;s+=o.x;}print(s);",str(sum(range(2,2002)))),
 "array":("var a=[1,2,3,4,5],s=0;for(var i=0;i<2000;i++){s+=a[i%5];}print(s);","6000"),
 "string":("var s='';for(var i=0;i<300;i++){s+='abc';}print(s.length);","900"),
 "closure":("function make(){var x=0;return function(){return ++x;};}var f=make(),s=0;for(var i=0;i<1000;i++){s+=f();}print(s);","500500"),
 "collection":("var m=new Map(),s=0;for(var i=0;i<200;i++){m.set(i,i+1);s+=m.get(i);}print(s);","20100"),
 "regexp":("var r=/ab+/;var s=0;for(var i=0;i<300;i++){if(r.test('abbb'))s++;}print(s);","300"),
 "json":("var s=0;for(var i=0;i<100;i++){s+=JSON.parse(JSON.stringify({x:2})).x;}print(s);","200"),
 "async":("Promise.resolve(42).then(function(v){print(v);});","42"),
}
def sha(p):
 with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--binary",type=P,required=True);p.add_argument("--out",type=P,required=True);p.add_argument("--repeats",type=int,default=3);a=p.parse_args()
 out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
 binary=a.binary.resolve();bh=sha(binary);node=shutil.which("node")
 engines={"vm":[str(binary),"--tier=vm-only"],"reference":[str(binary),"--tier=reference-only"]}
 if node:
  for e,flags in [("node",[]),("node_jitless",["--jitless"])]:
   engines[e]=[node,*flags,"-e","global.print=console.log;require(process.argv[1])"]
 rows=[]
 for name,(src,expected) in CASES.items():
  f=out/(name+".js");f.write_text(src+"\n")
  order=list(engines)*a.repeats;random.Random(name).shuffle(order)
  for j,engine in enumerate(order):
   metric=out/(name+"-"+str(j)+".time");start=time.monotonic()
   try:
    r=subprocess.run(["/usr/bin/time","-f","%M","-o",str(metric),*engines[engine],str(f)],capture_output=True,text=True,timeout=10)
    actual=r.stdout.strip(); stderr=r.stderr
    tierok=engine!="vm" or (stderr.splitlines()==["JX-TIER-ENTER: vm","JX-TIER: vm"])
    if engine=="reference":tierok=stderr.splitlines()==["JX-TIER-ENTER: interpreter","JX-TIER: interpreter"]
    ok=r.returncode==0 and actual==expected and tierok
    rss=int(metric.read_text().strip().splitlines()[-1]) if metric.exists() else None
    rows.append(dict(case=name,engine=engine,ms=round((time.monotonic()-start)*1000,3),rss_kib=rss,ok=ok,actual=actual,expected=expected,stderr=stderr[-500:],exit=r.returncode))
   except subprocess.TimeoutExpired:
    rows.append(dict(case=name,engine=engine,ok=False,error="timeout"))
  print(name,flush=True)
 if sha(binary)!=bh:raise RuntimeError("binary changed")
 summary=[]
 for name in CASES:
  for engine in engines:
   group=[r for r in rows if r["case"]==name and r["engine"]==engine]
   ok=all(r["ok"] for r in group)
   summary.append(dict(case=name,engine=engine,ok=ok,median_ms=round(statistics.median(r["ms"] for r in group),3) if ok else None,median_rss_kib=statistics.median(r["rss_kib"] for r in group) if ok else None))
 (out/"results.json").write_text(json.dumps(dict(binary_sha256=bh,debug_candidate=True,concurrent_builds=True,repeats=a.repeats,rows=rows,summary=summary),indent=2))
 for name in CASES: print(name,[(s["engine"],s["median_ms"]) for s in summary if s["case"]==name])
if __name__=="__main__":main()
