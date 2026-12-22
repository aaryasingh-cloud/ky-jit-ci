#!/usr/bin/env python3
"""Revalidate exact, previously independently-oracled combined Script inputs.
No reference fallback, no inferred pass, no mixing legacy x86 with LLVM Metal.
The historical source/adapter/oracle contracts are preserved, not expanded.
"""
import argparse, collections, concurrent.futures as cf, hashlib, json, pathlib, re, sys, tempfile
P=pathlib.Path
HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'universal_regression'))
import runner as r
HIST=P('/mnt/temp/jx-universal-matrix-20261126/baseline-full')
MODES={'metal-only':'compiled','vm-only':'vm','hybrid':None}
def readrows(p):
    with p.open() as f:
        for l in f:yield json.loads(l)
def sha_text(s):return hashlib.sha256(s.encode()).hexdigest()
def key(x):return x['suite'],x['file']
def oracle_ok(x):
    q=x.get('tier_oracle',[])
    return bool(x.get('tier_source_sha256')) and x.get('oracle') is not None and len({y['family'] for y in q if y['matches']})>=2 and all(y['matches'] for y in q)
def reconstruct(c,x):
    p=P(c['path'])
    if r.sha(p)!=c['source_sha256'] or c['source_sha256']!=x['source_sha256']:raise ValueError('original source changed')
    body=('"use strict";\n' if c.get('strict_prefix') else '')+p.read_text()
    parts=[]
    for n in c.get('headers',[]):
        v=(r.HERE/'assert_eq.js' if n=='@assertEq' else P(n)).read_text()
        if sha_text(v)!=x['helper_sha256'][n]:raise ValueError('helper changed')
        parts.append(v)
    alias=None
    if c['kind']=='mjsunit' and not re.search(r'\b(?:assert|compareArray)\b',body):
        names=['assertSame','assertEquals','assertTrue','assertFalse','assertThrows','assertArrayEquals','assertNotSame','assertNotEquals','assertNull','assertNotNull','assertInstanceof','assertDoesNotThrow']
        used=[n for n in names if re.search(r'\b'+n+r'\s*\(',body)]
        if used:
            alias='var assert = {'+','.join(k+':'+v for k,v in zip(['sameValue','notSameValue','throws','compareArray'],used[:4]))+'};\n'+('var compareArray = '+used[4]+';\n' if len(used)>4 else '')
            parts.append(alias)
    if (sha_text(alias) if alias else None)!=x['assertion_alias_sha256']:raise ValueError('assertion adapter changed')
    parts.append(body)
    for n in c.get('posts',[]):
        v=P(n).read_text()
        if sha_text(v)!=x['post_sha256'][n]:raise ValueError('post changed')
        parts.append(v)
    tail='\n;print(190734863);\n' if c.get('printing') or x['oracle'] else '\n;190734863;\n'
    src='\n;\n'.join(parts)+tail
    if sha_text(src)!=x['tier_source_sha256']:raise ValueError('combined source hash mismatch')
    return src
def classify(q,mode,want):
    enters=re.findall(r'^JX-TIER-ENTER: (\w+)$',q['stderr'],re.M)
    completions=re.findall(r'^JX-TIER: (\w+)$',q['stderr'],re.M)
    backends=re.findall(r'^JX-BACKEND: ([\w-]+)$',q['stderr'],re.M)
    allowed=['compiled','vm'] if mode=='hybrid' else [MODES[mode]]
    meta=dict(entered=enters,completed=completions,backend=backends)
    def ret(status,reason):return meta|dict(status=status,reason=reason)
    if 'interpreter' in enters+completions:return ret('FAIL','prohibited_ast_execution')
    if any(t not in allowed for t in enters+completions):return ret('FAIL','wrong_tier')
    if len(enters)>1 or len(completions)>1:return ret('FAIL','multiple_entry_or_completion')
    if q['timeout']:return ret('TIMEOUT','time_budget')
    if q['output_limited']:return ret('UNVERIFIED','output_limit')
    if q['code'] is None:return ret('UNVERIFIED','spawn_error')
    if q['code']<0:return ret('FAIL','signal')
    if q['code']!=0:return ret('FAIL' if enters else 'REJECTED','runtime_error' if enters else 'pre_entry_rejection')
    if len(enters)!=1 or enters!=completions:return ret('UNVERIFIED','missing_entry_or_completion')
    if enters==['compiled'] and backends!=['legacy-x86_64']:return ret('UNVERIFIED','unrecognized_native_backend')
    if enters==['vm'] and backends:return ret('FAIL','unexpected_native_backend')
    if q['stdout'].splitlines()!=want:return ret('FAIL','output_mismatch')
    # This is a corroborated CLI observation, not native assertion counts.
    return ret('OBSERVED_PASS','legacy_native_output_match' if enters==['compiled'] else 'vm_output_match')
def controls():
    def q(err,code=0,out='42\n'):return dict(stderr=err,stdout=out,code=code,timeout=False,output_limited=False)
    n='JX-BACKEND: legacy-x86_64\nJX-TIER-ENTER: compiled\nJX-TIER: compiled\n'
    v='JX-TIER-ENTER: vm\nJX-TIER: vm\n'
    a='JX-TIER-ENTER: interpreter\nJX-TIER: interpreter\n'
    for x,m,status in [(q(n),'metal-only','OBSERVED_PASS'),(q(v),'vm-only','OBSERVED_PASS'),(q(v),'hybrid','OBSERVED_PASS'),(q(v),'metal-only','FAIL'),(q(a),'hybrid','FAIL'),(q(''),'metal-only','UNVERIFIED'),(q(n,1),'metal-only','FAIL'),(q('jx: unsupported',1),'metal-only','REJECTED'),(q(n,0,'43\n'),'metal-only','FAIL'),(q(n+v),'hybrid','FAIL'),(q(n.replace('legacy-x86_64','unknown')),'metal-only','UNVERIFIED')]:
        assert classify(x,m,['42'])['status']==status,(x,m,status)
    print('11 strict evidence controls passed',flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--binary',type=P)
    ap.add_argument('--out',type=P)
    ap.add_argument('--limit-per-suite',type=int)
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--timeout',type=int,default=10)
    ap.add_argument('--controls-only',action='store_true')
    a=ap.parse_args();controls()
    if a.controls_only:return
    assert a.binary and a.out and r.sandbox_available()
    binary=a.binary.resolve(); pin=r.sha(binary)
    # Ensure the new CLI advertises tier selection: no legacy auto CLI replay.
    import subprocess
    helptext=subprocess.run([binary,'--help'],capture_output=True,text=True,timeout=5)
    assert '--tier=hybrid|metal-only|vm-only|reference-only' in helptext.stderr+helptext.stdout
    a.out.mkdir(parents=True,exist_ok=False);work=a.out/'work';work.mkdir()
    manifest={key(c):c for c in readrows(HIST/'manifest.jsonl')}
    xs=[x for x in readrows(HIST/'results.jsonl') if oracle_ok(x)]
    selected=[];by=collections.Counter()
    for x in xs:
        if a.limit_per_suite and by[x['suite']]>=a.limit_per_suite:continue
        selected.append(x);by[x['suite']]+=1
    provenance=dict(binary_sha256=pin,runner_sha256=r.sha(P(__file__)),historical_ledger_sha256=r.sha(HIST/'results.jsonl'),historical_manifest_sha256=r.sha(HIST/'manifest.jsonl'),eligible=len(xs),selected=len(selected),modes=list(MODES),by_suite=dict(by),certification='observed exact-script outputs; legacy x86 is not LLVM Metal')
    (a.out/'manifest.json').write_text(json.dumps(provenance,indent=2))
    def one(x):
        row=dict(suite=x['suite'],file=x['file'],source_sha256=x['tier_source_sha256'],tiers={})
        try:src=reconstruct(manifest[key(x)],x)
        except Exception as ex:
            row['tiers']={m:dict(status='UNVERIFIED',reason=str(ex)) for m in MODES};return row
        with tempfile.TemporaryDirectory(dir=work) as td:
            wd=P(td);wd.chmod(0o777);p=r.write(wd/'exact.js',src)
            for m in MODES:
                q=r.proc([binary,'--tier='+m,p],wd,a.timeout)
                row['tiers'][m]=classify(q,m,x['oracle']+['190734863'])|dict(process=q)
        return row
    counts={m:collections.Counter() for m in MODES}
    with (a.out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,row in enumerate(pool.map(one,selected),1):
            f.write(json.dumps(row)+'\n')
            for m,v in row['tiers'].items():counts[m][v['status']]+=1
            if i%25==0:print('PROGRESS',i,{m:dict(v) for m,v in counts.items()},flush=True)
    assert r.sha(binary)==pin
    summary=provenance|dict(completed=len(selected),counts={m:dict(v) for m,v in counts.items()},complete=True)
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
