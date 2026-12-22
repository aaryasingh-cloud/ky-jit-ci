#!/usr/bin/env python3
"""Compare an immutable candidate against a completed full official audit.
Reuse exact baseline scenario results rather than running them a second time.
All scenarios of selected files, including previous passes, are executed.
"""
import argparse, collections, hashlib, json, os, pathlib as P, re, shlex, subprocess as S
from full_bounded import digest, atomic
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--audit',type=P.Path,required=True)
    ap.add_argument('--candidate',type=P.Path,required=True)
    ap.add_argument('--out',type=P.Path,required=True)
    ap.add_argument('--threads',type=int,default=3,choices=[1,2,3])
    ap.add_argument('--harness',type=P.Path,default=P.Path('/tmp/jx-test262-official'))
    ap.add_argument('--host-bridge-only',action='store_true',help='measure adapter correction on same baseline binary, not engine gain')
    ap.add_argument('prefixes',nargs='*')
    a=ap.parse_args()
    root=P.Path('/home/azureuser/dataset/test262').resolve()
    harness=a.harness.resolve()
    base=json.loads((a.audit/'summary.json').read_text())
    assert base['complete'], 'baseline incomplete'
    meta=base['meta']
    adapter_sha=digest(harness/'node_modules/eshost/lib/agents/jx.js')
    if a.host_bridge_only:
        assert digest(a.candidate)==meta['binary_sha256'], 'host-only comparison requires identical engine'
    else:
        assert adapter_sha==meta['harness_sha256'], 'adapter changed'
    if (harness/'package-lock.json').exists():assert digest(harness/'package-lock.json')==meta['package_lock_sha256']
    assert S.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==meta['suite_commit']
    suite=hashlib.sha256()
    all_files=sorted(p for p in (root/'test').rglob('*.js') if p.is_file() and not p.name.startswith('.') and '_FIXTURE' not in str(p.relative_to(root)))
    for p in all_files:
        suite.update(p.relative_to(root).as_posix().encode()+b'\0'+bytes.fromhex(digest(p)))
    for p in sorted((root/'harness').rglob('*.js')):
        suite.update(str(p.relative_to(root)).encode()+b'\0'+bytes.fromhex(digest(p)))
    assert suite.hexdigest()==meta['suite_sha256'], 'suite changed'
    def ident(r):return ((harness/r['file']).resolve().relative_to(root).as_posix(),r['scenario'])
    def passed(r):
        stderr=r.get('rawResult',{}).get('stderr','') or ''
        return bool(r['result']['pass'] and not re.search(r'JX terminated by|Received unexpected signal|memory allocation of .* failed|out of memory|Cannot allocate memory|JX exited with code',stderr,re.I))
    before={}
    for p in sorted(a.audit.glob('[0-9]*.json')):
        for r in json.loads(p.read_text()):
            k=ident(r);assert k not in before;before[k]=passed(r)
    assert len(before)==base['counts']['executions'] and sum(before.values())==base['counts']['passed']
    prefixes=['test/'+p.strip('/') for p in a.prefixes]
    if a.host_bridge_only:
        selected={p.relative_to(root).as_posix() for p in all_files if any(x in p.read_bytes() for x in [b'detachArrayBuffer',b'$DETACHBUFFER'])}
        before={k:v for k,v in before.items() if k[0] in selected}
    else:
        assert prefixes
        before={k:v for k,v in before.items() if any(k[0]==p or k[0].startswith(p+'/') for p in prefixes)}
    files=sorted({k[0] for k in before})
    assert files
    a.out.mkdir(parents=True,exist_ok=True)
    candidate=a.candidate.resolve()
    manifest=dict(baseline=meta,candidate=str(candidate),candidate_sha256=digest(candidate),candidate_adapter_sha256=adapter_sha,host_bridge_only=a.host_bridge_only,threads=a.threads,files=files)
    mp=a.out/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest
    atomic(mp,manifest)
    w=a.out/'jx-limited';w.write_text('#!/bin/sh\nulimit -c 0\nulimit -v '+str(meta['as_kib'])+'\nexec '+shlex.quote(str(candidate))+' "$@"\n');w.chmod(0o755)
    after={}
    for i in range(0,len(files),250):
        part=files[i:i+250];partset=set(part);expected={k for k in before if k[0] in partset}
        p=a.out/f'{i:05}.json';tmp=p.with_suffix('.partial')
        if not p.exists():
            cmd=[str(harness/'node_modules/.bin/test262-harness'),'--host-type','jx','--host-path',str(w),'--test262-dir',str(root),'--includes-dir',str(root/'harness'),'--threads',str(a.threads),'--timeout',str(meta['timeout']),'--reporter','json','--reporter-keys','file,scenario,result,rawResult.stderr,rawResult.timeout',*[str(root/f) for f in part]]
            with tmp.open('w') as f,p.with_suffix('.stderr').open('w') as e:
                S.run(cmd,cwd=harness,stdout=f,stderr=e,env={**os.environ,'NODE_OPTIONS':'--max-old-space-size=768'},check=True)
            read=tmp
        else:read=p
        actual={}
        for r in json.loads(read.read_text()):
            k=ident(r);assert k not in actual and k not in after;actual[k]=passed(r)
        assert set(actual)==expected
        if read==tmp:tmp.replace(p)
        after.update(actual)
        g=sorted(k for k,v in after.items() if v and not before[k]);r=sorted(k for k,v in after.items() if not v and before[k])
        d=dict(executions=len(after),baseline_pass=sum(before[k] for k in after),candidate_pass=sum(after.values()),gained=len(g),regressed=len(r),net=len(g)-len(r),gained_ids=g,regressed_ids=r,complete=len(after)==len(before))
        atomic(a.out/'summary.json',d)
        print({k:v for k,v in d.items() if not k.endswith('_ids')},flush=True)
    assert digest(candidate)==manifest['candidate_sha256']
if __name__=='__main__':main()
