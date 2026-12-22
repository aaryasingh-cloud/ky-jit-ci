#!/usr/bin/env python3
"""Strict separate LLVM, transitional legacy-native, VM and hybrid evidence.
Historical expected source and outputs are imported, never replaced.
"""
import argparse,collections,concurrent.futures as cf,json,pathlib,re,tempfile,sys,subprocess
from strict_external_replay import readrows,key,reconstruct,oracle_ok,HIST,r
P=pathlib.Path
MODES=('metal-only','legacy-native-only','vm-only','hybrid')
BASELINE=P('/mnt/temp/jx-pbkdf-performance-20261128/p0-external-full/results.jsonl')
def classify(q,mode,want):
    enters=re.findall(r'^JX-TIER-ENTER: (\w+)$',q['stderr'],re.M)
    done=re.findall(r'^JX-TIER: (\w+)$',q['stderr'],re.M)
    backend=re.findall(r'^JX-BACKEND: ([\w-]+)$',q['stderr'],re.M)
    m=dict(entered=enters,completed=done,backend=backend)
    def out(s,reason):return m|dict(status=s,reason=reason)
    if 'interpreter' in enters+done:return out('FAIL','prohibited_ast_execution')
    allowed=['compiled','vm'] if mode=='hybrid' else ['vm'] if mode=='vm-only' else ['compiled']
    if any(t not in allowed for t in enters+done):return out('FAIL','wrong_execution_tier')
    if len(enters)>1 or len(done)>1:return out('FAIL','replayed_execution')
    if q['timeout']:return out('TIMEOUT','time_budget')
    if q['output_limited']:return out('UNVERIFIED','output_limit')
    if q['code'] is None:return out('UNVERIFIED','spawn_error')
    if q['code']<0:return out('FAIL','signal')
    if q['code']!=0:return out('FAIL' if enters else 'REJECTED','runtime_error' if enters else 'pre_entry_rejection')
    if len(enters)!=1 or enters!=done:return out('UNVERIFIED','missing_entry_or_completion')
    if enters==['vm']:
        if backend:return out('FAIL','unexpected_native_backend')
        label='vm'
    elif backend==['llvm21-metal']:
        if mode=='legacy-native-only':return out('FAIL','wrong_native_backend')
        label='llvm21_metal'
    elif backend==['legacy-x86_64']:
        if mode=='metal-only':return out('FAIL','wrong_native_backend')
        label='legacy_native'
    else:return out('UNVERIFIED','unknown_native_backend')
    if q['stdout'].splitlines()!=want:return out('FAIL','output_mismatch')
    return out('OBSERVED_PASS',label+'_output_match')
def controls():
    def q(s,out='42\n',code=0):return dict(stderr=s,stdout=out,code=code,timeout=False,output_limited=False)
    n='JX-BACKEND: llvm21-metal\nJX-TIER-ENTER: compiled\nJX-TIER: compiled\n'
    l=n.replace('llvm21-metal','legacy-x86_64')
    v='JX-TIER-ENTER: vm\nJX-TIER: vm\n'
    a=v.replace('vm','interpreter')
    cases=[(q(n),'metal-only','OBSERVED_PASS'),(q(l),'legacy-native-only','OBSERVED_PASS'),(q(v),'vm-only','OBSERVED_PASS'),(q(l),'metal-only','FAIL'),(q(n),'legacy-native-only','FAIL'),(q(v),'metal-only','FAIL'),(q(a),'hybrid','FAIL'),(q(l+v),'hybrid','FAIL'),(q(n),'hybrid','OBSERVED_PASS'),(q(l),'hybrid','OBSERVED_PASS'),(q(v),'hybrid','OBSERVED_PASS'),(q(''),'metal-only','UNVERIFIED'),(q(n,code=1),'metal-only','FAIL'),(q(n,out='43\n'),'metal-only','FAIL'),(q('jx: reject',code=1),'metal-only','REJECTED')]
    for p,m,s in cases:assert classify(p,m,['42'])['status']==s,(p,m,s)
    print(len(cases),'strict Metal evidence controls passed',flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--binary',type=P);ap.add_argument('--out',type=P)
    ap.add_argument('--suite');ap.add_argument('--mode',action='append',choices=MODES)
    ap.add_argument('--limit',type=int);ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--timeout',type=int,default=8);ap.add_argument('--controls-only',action='store_true')
    a=ap.parse_args();controls()
    if a.controls_only:return
    assert a.binary and a.out and r.sandbox_available()
    binary=a.binary.resolve();pin=r.sha(binary);modes=a.mode or list(MODES)
    p=subprocess.run([binary,'--help'],capture_output=True,text=True,timeout=5)
    assert 'legacy-native-only' in p.stdout+p.stderr
    a.out.mkdir(parents=True,exist_ok=False);work=a.out/'work';work.mkdir()
    sources={key(x):x for x in readrows(HIST/'manifest.jsonl')}
    baseline={key(x):x for x in readrows(BASELINE)}
    xs=[x for x in readrows(HIST/'results.jsonl') if oracle_ok(x) and (a.suite is None or x['suite']==a.suite)]
    if a.limit:xs=xs[:a.limit]
    provenance=dict(binary_sha256=pin,runner_sha256=r.sha(P(__file__)),reconstruction_sha256=r.sha(P(__file__).with_name('strict_external_replay.py')),baseline_sha256=r.sha(BASELINE),selected=len(xs),modes=modes,suite=a.suite,certification='observed exact-script outputs, separate backend identity')
    (a.out/'manifest.json').write_text(json.dumps(provenance,indent=2))
    def one(x):
        row=dict(suite=x['suite'],file=x['file'],source_sha256=x['tier_source_sha256'],tiers={})
        try:src=reconstruct(sources[key(x)],x)
        except Exception as ex:
            row['tiers']={m:dict(status='UNVERIFIED',reason=str(ex)) for m in modes};return row
        with tempfile.TemporaryDirectory(dir=work) as td:
            wd=P(td);wd.chmod(0o777);p=r.write(wd/'exact.js',src)
            for m in modes:
                q=r.proc([binary,'--tier='+m,p],wd,a.timeout)
                row['tiers'][m]=classify(q,m,x['oracle']+['190734863'])|dict(process=q)
        return row
    counts={m:collections.Counter() for m in modes};changes={m:collections.Counter() for m in modes};backends={m:collections.Counter() for m in modes}
    with (a.out/'results.jsonl').open('x',buffering=1) as ledger,cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,row in enumerate(pool.map(one,xs),1):
            ledger.write(json.dumps(row)+'\n')
            for m,z in row['tiers'].items():
                counts[m][z['status']]+=1
                if z['status']=='OBSERVED_PASS':backends[m][z['reason']]+=1
                oldmode='metal-only' if m=='legacy-native-only' else m
                if m=='metal-only':continue # old native ledger was NOT LLVM.
                old=baseline.get(key(row),{}).get('tiers',{}).get(oldmode,{}).get('status')
                if old is None:changes[m]['unmatched']+=1
                elif old!='OBSERVED_PASS' and z['status']=='OBSERVED_PASS':changes[m]['new_pass']+=1
                elif old=='OBSERVED_PASS' and z['status']!='OBSERVED_PASS':changes[m]['regression']+=1
                else:changes[m]['unchanged']+=1
            if i%25==0:print('PROGRESS',i,{m:dict(v) for m,v in counts.items()},'CHANGES',{m:dict(v) for m,v in changes.items()},flush=True)
    assert r.sha(binary)==pin
    summary=provenance|dict(completed=len(xs),counts={m:dict(v) for m,v in counts.items()},changes={m:dict(v) for m,v in changes.items()},pass_backends={m:dict(v) for m,v in backends.items()},complete=True)
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
