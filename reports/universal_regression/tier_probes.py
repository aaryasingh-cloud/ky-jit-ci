#!/usr/bin/env python3
"""Exact computed-value checks for JX's VM and compiled CLI lanes."""
import argparse,json,pathlib,tempfile,collections
import runner as r
P=pathlib.Path
CASES=[
 ('integer-arithmetic','var answer=(123*17-91)/2;',1000),
 ('loop-sum','var answer=0; for(var i=0;i<100;i++) answer+=i;',4950),
 ('function-call','function f(x){return x*3+1;} var answer=f(14);',43),
 ('float-arithmetic','var answer=1.25*4+0.5;',5.5),
 ('branch','var x=9; var answer=x>5?x*7:x-1;',63),
 ('array-read','var a=[3,5,7,11]; var answer=a[1]+a[3];',16),
 ('bitwise','var answer=(305419896 ^ 252645135) >>> 0;',int(305419896^252645135)),
 ('closure','function outer(x){return function(y){return x+y;};} var f=outer(40);var answer=f(2);',42),
]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--binary',type=P,default=r.FROZEN/'jx');ap.add_argument('--native',type=P,default=r.FROZEN/'jx-test262');arg=ap.parse_args()
 assert r.sandbox_available()
 arg.out.mkdir(parents=True,exist_ok=False);rows=[]
 for name,body,expected in CASES:
  with tempfile.TemporaryDirectory(dir=arg.out) as d:
   wd=P(d);wd.chmod(0o777)
   src=r.write(wd/'exact.js',body+'\nanswer;\n')
   post=r.write(wd/'print-result.js',';(typeof print==="function"?print:console.log)(answer);\n')
   r.write(wd/'shell_driver.cjs',(r.HERE/'shell_driver.cjs').read_text())
   refs=[]
   for n,f,p,k in r.ENGINE_SPECS:
    if not p.is_file():continue
    cmd=r.command(p,k,[],src,[post],wd,False)
    result=r.proc(cmd,wd,8)
    refs.append(dict(engine=n,family=f,matches=r.clean(result) and result['stdout'].splitlines()==[str(expected)],process=result))
   assert len({x['family'] for x in refs if x['matches']})>=2
   assert all(x['matches'] for x in refs),refs
   ev=wd/'native.json';nativesrc=r.write(wd/'assert-value.js',body+f'\nif(answer!=={expected}) throw Error("computed result mismatch");\n')
   nr=r.proc([arg.native.resolve(),'--source',nativesrc,'--evidence',ev],wd,8)
   evidence=r.jread(ev) if r.clean(nr) and ev.is_file() else None
   nv=r.native_verdict(evidence)
   tiers={}
   for t in ('vm','compiled'):
    q=r.proc([arg.binary.resolve(),src],wd,8,{'JX_TRACE_TIER':'1',**({'JX_FORCE_VM':'1'} if t=='vm' else {})})
    tiers[t]=r.compare_tier(q,t,[str(expected)])|dict(process=q)
   # Distinguish a wrong CLI completion value from incorrect arithmetic:
   # compiled print is a separate observation, not a substitute VM pass.
   printed=r.write(wd/'print-exact.js',body+'\nprint(answer);\n')
   pr=r.proc([arg.binary.resolve(),printed],wd,8,{'JX_TRACE_TIER':'1'})
   printed_tier=r.compare_tier(pr,'compiled',[str(expected)])|dict(process=pr)
   row=dict(name=name,source=src.read_text(),source_sha256=r.sha(src),expected=expected,reference=refs,jx_native=dict(verdict=nv,evidence=evidence,process=nr),tiers=tiers,compiled_print=printed_tier)
   rows.append(row);print(name,expected,nv,{k:v['status'] for k,v in tiers.items()},flush=True)
 (arg.out/'results.json').write_text(json.dumps(rows,indent=2))
 summary={t:dict(collections.Counter(x['tiers'][t]['status'] for x in rows)) for t in ('vm','compiled')}
 summary['compiled_print']=dict(collections.Counter(x['compiled_print']['status'] for x in rows))
 (arg.out/'summary.json').write_text(json.dumps(dict(cases=len(rows),tiers=summary,complete=True),indent=2))
if __name__=='__main__':main()
