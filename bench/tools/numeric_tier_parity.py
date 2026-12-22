#!/usr/bin/env python3
"""Deterministic arithmetic parity across explicit JX execution tiers."""
import argparse, json, os, pathlib, subprocess, tempfile
p=argparse.ArgumentParser()
p.add_argument("jx")
p.add_argument("--node",default="node")
p.add_argument("--jsc")
p.add_argument("--jsc-lib")
p.add_argument("--output",required=True)
a=p.parse_args()
values=["0","1","-1","2","2147483647","2147483648","4294967295","4294967296","4294967297","-4294967295","-4294967297","3.9","-3.9","NaN","Infinity","-Infinity","1e30","-1e30","true","null","undefined"]
cases=[("clz32",f"Math.clz32({v})") for v in values]
cases += [("clz32","Math.clz32()"),("clz32","Math.clz32(1,2)")]
cases += [("unsigned_shift",f"({v}) >>> ({s})") for v,s in [
("-1","0"),("-1","1"),("-1","31"),("-1","32"),("-1","-1"),
("2147483648","0"),("4294967295","0"),("4294967296","0"),
("-4294967297","0"),("3.9","0"),("-3.9","0"),
("NaN","0"),("Infinity","0"),("-Infinity","0"),("1e30","0"),
("true","0"),("null","0"),("undefined","0"),("1","33")]]
env=os.environ.copy()
for k in ("JX_FORCE_VM","JX_TRACE_TIER"):env.pop(k,None)
def run(cmd, e=env):
    try:
        r=subprocess.run(cmd,env=e,capture_output=True,text=True,timeout=5)
        return {"rc":r.returncode,"stdout":r.stdout.strip(),"stderr":r.stderr.strip()}
    except subprocess.TimeoutExpired:
        return {"rc":124,"stdout":"","stderr":"timeout"}
def classify(r,expected):
    if r["rc"]==0:return "match" if r["stdout"]==expected else "mismatch"
    if "fallback:" in r["stderr"] or "unsupported" in r["stderr"].lower():return "unsupported"
    return "error"
rows=[]
with tempfile.TemporaryDirectory(prefix="jx-numeric-parity-") as td:
    src=pathlib.Path(td)/"case.js"
    for kind,expr in cases:
        ref=run([a.node,"-p",expr])
        assert ref["rc"]==0,(expr,ref)
        expected=ref["stdout"]
        if a.jsc:
            jenv=dict(env)
            if a.jsc_lib:jenv["LD_LIBRARY_PATH"]=a.jsc_lib
            other=run([a.jsc,"-e",f"print({expr});"],jenv)
            assert other["rc"]==0 and other["stdout"]==expected,(expr,ref,other)
        src.write_text(expr+";\n")
        vm=run([a.jx,str(src)],dict(env,JX_FORCE_VM="1"))
        src.write_text(f"print({expr});\n")
        native=run([a.jx,"--lower-err",str(src)],dict(env,JX_TRACE_TIER="1"))
        row={"group":kind,"expression":expr,"expected":expected,"vm":vm,"metal":native}
        for mode in ("vm","metal"):row[mode]["status"]=classify(row[mode],expected)
        rows.append(row)
        print(kind,expr,"VM",row["vm"]["status"],"Metal",row["metal"]["status"],flush=True)
summary={}
for group in ("clz32","unsigned_shift"):
    summary[group]={}
    for mode in ("vm","metal"):
        summary[group][mode]={status:sum(r["group"]==group and r[mode]["status"]==status for r in rows) for status in ("match","mismatch","unsupported","error")}
pathlib.Path(a.output).write_text(json.dumps({"summary":summary,"cases":rows},indent=2)+"\n")
print(json.dumps(summary,indent=2))
