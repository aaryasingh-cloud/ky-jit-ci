#!/usr/bin/env python3
"""Differential validation of guarded counted-loop execution, not a timing test."""
import argparse, os, pathlib, random, re, subprocess, tempfile
p=argparse.ArgumentParser()
p.add_argument("jx")
p.add_argument("--cases",type=int,default=64)
p.add_argument("--node",default="node")
p.add_argument("--baseline",action="store_true",help="do not require region trace")
a=p.parse_args()
rng=random.Random(0x4A58)
lines=['const out=typeof console==="object"?s=>console.log(s):print;']
for n in range(a.cases):
    size=rng.randrange(64,180)
    offset=rng.randrange(-100,100)
    step=rng.randrange(2,11)
    mul=rng.randrange(1,15)
    descending=n%2==1
    init,cmp,upd=(size-1,">=","--") if descending else (0,"<","++")
    bound=0 if descending else size
    lines += ["{",
        f"const m=new WeakMap(), keys=[], bound={bound};",
        f"for(let i={init};i{cmp}bound;i{upd}){{",
        f"const k={{i, x:i*{mul}+({offset})}};",
        f"m.set(k,{{k,v:i*{mul}+({offset})}});",
        f"if(i%{step}===0)keys.push(k);",
        "}",
        "let sum=0;",
        'for(const k of keys){const v=m.get(k);if(v.k!==k||v.v!==k.x)throw Error("identity");sum+=v.v;}',
        f'out("{n}:"+keys.length+":"+sum);',
        "}"]
with tempfile.TemporaryDirectory(prefix="jx-counted-diff-") as d:
    script=pathlib.Path(d)/"cases.js"
    script.write_text("\n".join(lines))
    def run(exe,env):
        r=subprocess.run([exe,str(script)],env=env,capture_output=True,text=True,timeout=60,check=True)
        return r.stdout,r.stderr
    env=os.environ.copy()
    expected,_=run(a.node,env)
    off,_=run(str(pathlib.Path(a.jx).resolve()),dict(env,JX_DISABLE_COUNTED_REGION="1"))
    on,trace=run(str(pathlib.Path(a.jx).resolve()),dict(env,JX_TRACE_LOOP_PLAN="1"))
    assert on==off==expected, "differential output mismatch"
    selected=len(re.findall(r"jx: counted region:",trace))
    assert a.baseline or selected==a.cases,(selected,a.cases,trace)
    print(f"COUNTED_DIFFERENTIAL_OK cases={a.cases} selected={selected} node=match generic=match")
