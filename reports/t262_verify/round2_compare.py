#!/usr/bin/env python3
"""Exact paired Test262 comparison on immutable binaries, using the full
audit's 10s / 3 GB per-process limit. Never changes suite or adapter.
Shards can be resumed; each records all observed passes and failures."""
import argparse,collections,hashlib,json,os,pathlib as P,re,shlex,subprocess as S
import yaml
from full_bounded import digest,atomic
ROOT=P.Path('/home/azureuser/dataset/test262').resolve()
HARNESS=P.Path('/tmp/jx-test262-official').resolve()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--baseline',required=True,type=P.Path)
    ap.add_argument('--candidate',required=True,type=P.Path)
    ap.add_argument('--out',required=True,type=P.Path)
    ap.add_argument('dirs',nargs='+')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    paths=set()
    for d in a.dirs:
        p=ROOT/'test'/d
        if p.is_file(): paths.add(p)
        else: paths.update(p.rglob('*.js'))
    files=sorted(p for p in paths if not p.name.startswith('.') and '_FIXTURE' not in str(p.relative_to(ROOT)))
    if not files:raise SystemExit('no matching files')
    bins={k:v.resolve() for k,v in [('baseline',a.baseline),('candidate',a.candidate)]}
    manifest=dict(binaries={k:dict(path=str(v),sha256=digest(v)) for k,v in bins.items()},suite_commit=S.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),adapter_sha256=digest(HARNESS/'node_modules/eshost/lib/agents/jx.js'),timeout=10000,as_kib=3000000,threads=2,files=[p.relative_to(ROOT).as_posix() for p in files])
    mp=a.out/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise SystemExit('manifest mismatch')
    atomic(mp,manifest)
    for k,v in bins.items():
        w=a.out/(k+'-limited');w.write_text('#!/bin/sh\nulimit -c 0\nulimit -v 3000000\nexec '+shlex.quote(str(v))+' "$@"\n');w.chmod(0o755)
    cumulative={k:{} for k in bins}
    for i in range(0,len(files),100):
        part=files[i:i+100];expected=set()
        for p in part:
            rel=p.relative_to(ROOT).as_posix()
            m=re.search(r'/\*---(.*?)---\*/',p.read_text(errors='replace'),re.S)
            flags=set((yaml.safe_load(m[1]) or {}).get('flags',[])) if m else set()
            if 'onlyStrict' not in flags:expected.add((rel,'default'))
            if 'noStrict' not in flags and 'raw' not in flags:expected.add((rel,'strict mode'))
        for k in bins:
            path=a.out/f'{i:05}-{k}.json'
            tmp=path.with_suffix('.partial')
            if not path.exists():
                cmd=[str(HARNESS/'node_modules/.bin/test262-harness'),'--host-type','jx','--host-path',str(a.out/(k+'-limited')),'--test262-dir',str(ROOT),'--includes-dir',str(ROOT/'harness'),'--threads','2','--timeout','10000','--reporter','json','--reporter-keys','file,scenario,result,rawResult.stderr,rawResult.timeout',*[str(p) for p in part]]
                with tmp.open('w') as f, path.with_suffix('.stderr').open('w') as err:
                    proc=S.run(cmd,cwd=HARNESS,stdout=f,stderr=err,env={**os.environ,'NODE_OPTIONS':'--max-old-space-size=768'})
                if proc.returncode:raise RuntimeError(f'harness exited {proc.returncode}')
                read=tmp
            else:read=path
            rows=json.loads(read.read_text());actual={}
            for row in rows:
                ident=((HARNESS/row['file']).resolve().relative_to(ROOT).as_posix(),row['scenario'])
                if ident in actual or ident in cumulative[k]:raise RuntimeError(f'duplicate {ident}')
                stderr=row.get('rawResult',{}).get('stderr','') or ''
                host=bool(re.search(r'JX terminated by|Received unexpected signal|memory allocation of .* failed|out of memory|Cannot allocate memory|JX exited with code',stderr,re.I))
                actual[ident]=bool(row['result']['pass'] and not host)
            if expected!=set(actual):raise RuntimeError(f'coverage mismatch {k}: {expected-set(actual)} {set(actual)-expected}')
            if read==tmp:tmp.replace(path)
            cumulative[k].update(actual)
        before=cumulative['baseline'];after=cumulative['candidate']
        assert before.keys()==after.keys()
        gained=sorted(k for k in before if not before[k] and after[k]);regressed=sorted(k for k in before if before[k] and not after[k])
        result=dict(executions=len(before),baseline_pass=sum(before.values()),candidate_pass=sum(after.values()),gained=len(gained),regressed=len(regressed),net=len(gained)-len(regressed),gained_ids=gained,regressed_ids=regressed,complete=i+len(part)==len(files))
        atomic(a.out/'summary.json',result)
        print({k:v for k,v in result.items() if not k.endswith('_ids')},flush=True)
    for k,v in bins.items():
        if digest(v)!=manifest['binaries'][k]['sha256']:raise RuntimeError('binary changed')
if __name__=='__main__':main()
