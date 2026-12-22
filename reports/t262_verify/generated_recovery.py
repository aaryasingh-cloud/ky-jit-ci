#!/usr/bin/env python3
"""Retest exact generated Unicode cases with the unchanged official harness.
Each completed shard records every expected scenario, including failures.
Prioritize earlier regressions, then cover all remaining generated files.
"""
import pathlib as P, subprocess as S, json, sys, hashlib, yaml, os, re
root=P.Path('/home/azureuser/dataset/test262').resolve(); h=P.Path('/tmp/jx-test262-official')
b=P.Path(sys.argv[1]).resolve();tag=sys.argv[2];threads=int(sys.argv[3]) if len(sys.argv)>3 else 3
base=json.load(open('/tmp/jx-next5000-gate-stats.json'))['results']['core']
prev=json.load(open('/tmp/jx-next7k-wave6-stats.json'))['results']['core']
old=set(map(tuple,base['failed_ids'])); recent=set(map(tuple,prev['failed_ids']))
regressed={p for p,s in recent-old if '/property-escapes/generated/' in p}
files=sorted((root/'test/built-ins/RegExp/property-escapes/generated').glob('*.js'),key=lambda p:(p.relative_to(root/'test').as_posix() not in regressed,p.name))
wrapper=P.Path('/tmp/jx-next7k-'+tag+'-limited')
wrapper.write_text('#!/bin/sh\nulimit -c 0\nulimit -v 3000000\nexec '+str(b)+' "$@"\n');wrapper.chmod(0o755)
sha=hashlib.file_digest(b.open('rb'),'sha256').hexdigest()
observed=set();failed=set()
for i in range(0,len(files),12):
    chunk=files[i:i+12];expected=set()
    for p in chunk:
        rel=p.relative_to(root/'test').as_posix();m=re.search(r'/\*---(.*?)---\*/',p.read_text(errors='replace'),re.S)
        flags=set((yaml.safe_load(m[1]) or {}).get('flags',[])) if m else set()
        if 'onlyStrict' not in flags:expected.add((rel,'default'))
        if 'noStrict' not in flags and 'raw' not in flags:expected.add((rel,'strict mode'))
    log=P.Path(f'/tmp/jx-next7k-{tag}-{i}.json')
    with log.open('w') as f:
        p=S.run([str(h/'node_modules/.bin/test262-harness'),'--host-type','jx','--host-path',str(wrapper),'--test262-dir',str(root),'--includes-dir',str(root/'harness'),'--threads',str(threads),'--timeout','6000','--reporter','json','--reporter-keys','file,scenario,result,rawResult.stderr',*[str(x) for x in chunk]],cwd=h,stdout=f,stderr=S.STDOUT,env={**os.environ,'NODE_OPTIONS':'--max-old-space-size=768'})
    if p.returncode:raise RuntimeError(f'harness exit {p.returncode}')
    actual=set();bad=set()
    for row in json.loads(log.read_text()):
        rel=(h/row['file']).resolve().relative_to(root/'test').as_posix();ident=(rel,row['scenario'])
        if ident in actual:raise RuntimeError(f'duplicate {ident}')
        actual.add(ident)
        if not row['result']['pass']:bad.add(ident)
    assert expected==actual,(len(expected),len(actual),list(expected-actual)[:4])
    assert not observed&actual
    observed|=actual;failed|=bad
    result=dict(binary=str(b),sha256=sha,observed_ids=sorted(observed),failed_ids=sorted(failed),counts=[len(observed),len(observed-failed),len(failed)],gained=len((old&observed)-failed),regressed=len(failed-old),complete=i+len(chunk)==len(files))
    path=P.Path(f'/tmp/jx-next7k-{tag}-generated.json');tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(path)
    print(i+len(chunk),len(files),result['counts'],'recovered from previous',len((recent&observed)-failed)-len(failed-recent),flush=True)
