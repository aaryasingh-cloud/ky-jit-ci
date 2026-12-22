#!/usr/bin/env python3
"""Cross-family semantic smoke tests with fixed expected output and tier evidence."""
import argparse, json, pathlib
import strict_vm_test262_replay as R
T=R.trusted
P=pathlib.Path
CASES={
 "getter_callback_closure":("var x=0;var o={get n(){x++;return x;}};function f(){return o.n+o.n;}print(f(),x);","3 2"),
 "setter_descriptor":("var x=0,o={};Object.defineProperty(o,'n',{set:function(v){x=v+1;},get:function(){return x;}});o.n=8;print(o.n);","9"),
 "proxy_reflect":("var o={n:5};var p=new Proxy(o,{get:function(t,k){return Reflect.get(t,k)+1;}});print(p.n);","6"),
 "finally_nested_call":("var s='';function f(){try{s+='a';return 3;}finally{s+='b';}}print(f(),s);","3 ab"),
 "iterator_callback":("var sum=0;for(var v of [1,2,3]){sum+=v;}print(sum);","6"),
 "promise_jobs":("var s='a';Promise.resolve(1).then(function(v){print(s+v);});s+='b';","ab1"),
 "utf16":("var s='\\ud800';print(s.length,s.charCodeAt(0),s===String.fromCharCode(55296));","1 55296 true"),
 "shared_buffer_views":("var b=new ArrayBuffer(4),a=new Uint8Array(b),v=new DataView(b);a[0]=7;print(v.getUint8(0));","7"),
 "collection_callback":("var a=[1,2,3].map(function(x){return x*2;});var m=new Map();m.set('k',a[2]);print(m.get('k'));","6"),
 "exception_identity":("var o={};function f(){throw o;}try{f();}catch(e){print(e===o);}","true"),
}
def main():
 p=argparse.ArgumentParser();p.add_argument("--binary",type=P,required=True);p.add_argument("--out",type=P,required=True);a=p.parse_args()
 out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
 binary=a.binary.resolve();bh=T.digest(binary);rows=[]
 for name,(src,expected) in CASES.items():
  f=out/(name+".js");f.write_text(src+"\n")
  z=R.vm_run(binary,[f],5,out)
  actual=z["stdout"].strip()
  tier=z["tier_evidence"]
  passed=T.verdict_positive(z,False)[0]=="pass" and actual==expected and tier==dict(entered=["vm"],completed=["vm"],backend=[])
  rows.append(dict(name=name,expected=expected,actual=actual,pass_=passed,source_sha256=T.digest(f),evidence=T.evidence(z)))
  print(name, "PASS" if passed else "FAIL",repr(actual),flush=True)
 if T.digest(binary)!=bh:raise RuntimeError("binary changed")
 (out/"results.json").write_text(json.dumps(dict(binary_sha256=bh,rows=rows),indent=2))
 print(sum(r["pass_"] for r in rows),"/",len(rows),"passed",flush=True)
 if not all(r["pass_"] for r in rows):raise SystemExit(1)
if __name__=="__main__":main()
