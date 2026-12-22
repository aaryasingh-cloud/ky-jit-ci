#!/usr/bin/env python3
"""Complete disjoint partitions of the original core group using exact scenario IDs."""
import pathlib as P, subprocess as S, json, re, sys, hashlib, yaml, os
root=P.Path('/home/azureuser/dataset/test262').resolve()
h=P.Path('/tmp/jx-test262-official')
b=P.Path(sys.argv[1]).resolve();tag=sys.argv[2]
groups=['String','Number','BigInt','RegExp-other','RegExp-generated']
if len(sys.argv)>3:groups=[g for g in groups if g in sys.argv[3:]]
base=json.load(open('/tmp/jx-next5000-gate-stats.json'))['results']['core']
old={tuple(t) for t in base['failed_ids']}
out={}
wrapper=P.Path('/tmp/jx-next7k-'+tag+'-limited')
wrapper.write_text('#!/bin/sh\nulimit -c 0\nulimit -v 3000000\nexec '+str(b)+' "$@"\n');wrapper.chmod(0o755)
def partition(rel):
    return ('RegExp-generated' if '/property-escapes/generated/' in rel else 'RegExp-other') if rel.startswith('built-ins/RegExp/') else rel.split('/')[1]
for g in groups:
    files=sorted(p for p in (root/'test'/'built-ins'/g.split('-')[0]).rglob('*.js') if '_FIXTURE' not in p.name and not p.name.startswith('.') and partition(p.relative_to(root/'test').as_posix())==g)
    expected=set()
    for p in files:
        rel=p.relative_to(root/'test').as_posix()
        m=re.search(r'/\*---(.*?)---\*/',p.read_text(errors='replace'),re.S)
        flags=set((yaml.safe_load(m[1]) or {}).get('flags',[])) if m else set()
        if 'onlyStrict' not in flags:expected.add((rel,'default'))
        if 'noStrict' not in flags and 'raw' not in flags:expected.add((rel,'strict mode'))
    actual=set();failed=set()
    for i in range(0,len(files),350):
        part=files[i:i+350]
        log=P.Path(f'/tmp/jx-next7k-{tag}-{g}-{i}.json')
        with log.open('w') as f:
            p=S.run([str(h/'node_modules/.bin/test262-harness'),'--host-type','jx','--host-path',str(wrapper),'--test262-dir',str(root),'--includes-dir',str(root/'harness'),'--threads','2','--timeout','6000','--reporter','json','--reporter-keys','file,scenario,result,rawResult.stderr',*[str(x) for x in part]],cwd=h,stdout=f,stderr=S.STDOUT,env={**os.environ,'NODE_OPTIONS':'--max-old-space-size=768'})
        if p.returncode:raise RuntimeError(f'{g} {i} harness exit {p.returncode}')
        for row in json.loads(log.read_text()):
            rel=(h/row['file']).resolve().relative_to(root/'test').as_posix();ident=(rel,row['scenario'])
            if ident in actual:raise RuntimeError(f'duplicate {ident}')
            actual.add(ident)
            if not row['result']['pass']:failed.add(ident)
    assert expected==actual,(g,len(expected),len(actual),list(expected-actual)[:4],list(actual-expected)[:4])
    ob={t for t in old if partition(t[0])==g}
    assert ob<=expected
    out[g]=dict(counts=[len(actual),len(actual-failed),len(failed)],gained=len(ob-failed),regressed=len(failed-ob),failed_ids=sorted(failed),gained_ids=sorted(ob-failed),regressed_ids=sorted(failed-ob),valid=True)
    P.Path(f'/tmp/jx-next7k-{tag}-core-partitions.json').write_text(json.dumps(dict(binary=str(b),sha256=hashlib.file_digest(b.open('rb'),'sha256').hexdigest(),results=out)))
    print(g,{k:v for k,v in out[g].items() if not k.endswith('_ids')},flush=True)
