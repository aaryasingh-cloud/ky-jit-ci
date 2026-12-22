#!/usr/bin/env python3
"""Report-only inventory from the existing campaign. Never executes guest code."""
import collections, csv, hashlib, json, pathlib, re, sys, time
R=pathlib.Path('/mnt/sharedata/cargo-target')
D=R/'agent4-full-assigned-scope-merge-baseline'
OUT=R/'agent4-final-handoff'
OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def family(rel, supplied):
    p=rel.split('/')
    if p[:3]==['test','built-ins','Temporal'] and len(p)>3:return 'Temporal/'+p[3]
    if p[:3]==['test','built-ins','RegExp'] and len(p)>3:return 'RegExp/'+('/'.join(p[3:5]) if p[3]=='prototype' and len(p)>5 else 'constructor/statics')
    if p[:3]==['test','built-ins','Date']:return 'Date/'+('prototype' if len(p)>3 and p[3]=='prototype' else 'constructor/statics')
    if p[:3]==['test','built-ins','String']:return 'String/'+(p[4] if len(p)>5 and p[3]=='prototype' else 'constructor/statics')
    return supplied
def diagnosis(r):
    reason=r.get('reason','')
    phase=next((r[k] for k in ('execution','witness','parse') if k in r and (r[k].get('code',0)!=0 or r[k].get('timeout'))),r.get('execution',r.get('parse',{})))
    diag='\n'.join(x for x in phase.get('stderr_tail','').strip().splitlines() if not x.startswith('JX-TIER'))
    low=diag.lower()
    if r['status']=='unverified':kind='Verification evidence missing or ambiguous'
    elif 'wrong_tier' in reason or 'fallback' in reason:kind='Execution-tier violation'
    elif phase.get('timeout') or 'timeout' in reason:kind='Execution timeout'
    elif 'unsupported' in low or 'not supported' in low or 'clean refusal' in low or 'requires continuation' in low or 'not implemented' in low:kind='Unsupported semantic/continuation path'
    elif 'undefined is not a function' in low or 'not a function' in low:kind='Callable lookup/dispatch or missing builtin'
    elif 'requires new' in low:kind='Constructor versus method dispatch'
    elif 'incompatible' in low and 'receiver' in low:kind='Native receiver brand/internal slots'
    elif 'property bag' in low or 'calendar' in low or 'timezone' in low or 'argument' in low or 'conversion' in low:kind='Argument/property-bag/calendar/time-zone conversion'
    elif 'rangeerror' in low:kind='Range validation/numeric/rounding discrepancy'
    elif 'uncaught exception' in low:kind='Unresolved assertion or exception (needs reproduction)'
    elif 'assert' in low or 'witness' in reason:kind='Assertion/witness mismatch (needs reproduction)'
    elif 'parse' in reason or 'syntaxerror' in low:kind='Frontend or negative-phase mismatch'
    elif 'signal' in reason or (isinstance(phase.get('code'),int) and phase['code']<0):kind='Process termination'
    else:kind='Unclassified failure (needs reproduction)'
    return kind,diag,reason
def collect(label):
    m=json.loads((D/'manifest.json').read_text())
    raw=(D/'results.jsonl').read_bytes()
    # A concurrent writer may have an incomplete final line. Never treat it as a failure.
    lines=raw.splitlines()
    if raw and not raw.endswith(b'\n'):lines=lines[:-1]
    rows=[json.loads(l) for l in lines]
    planned={(f,s):family(f,k) for k,f,s in m['scenarios']}
    assert len(planned)==len(m['scenarios'])==23789
    ids={(r['file'],r['scenario']) for r in rows}
    assert len(ids)==len(rows) and ids<=planned.keys()
    allstats=collections.defaultdict(collections.Counter); groups=collections.Counter()
    for fam in planned.values():allstats[fam]['planned']+=1
    failed=[]
    for r in rows:
        fam=planned[(r['file'],r['scenario'])]
        status=r['status'];allstats[fam]['observed']+=1
        if status=='pass':allstats[fam][r.get('reason','pass')]+=1
        else:
            allstats[fam][status]+=1
            kind,diag,reason=diagnosis(r)
            groups[(fam,status,kind,reason,diag)]+=1
            failed.append(dict(family=fam,root_cause_category=kind,diagnostic=diag,reason=reason,**{k:r.get(k) for k in ('file','scenario','status','source_sha256','compiled_sha256','header_sha256')}))
    complete=False
    s=None
    if (D/'summary.json').exists():
        try:s=json.loads((D/'summary.json').read_text())
        except json.JSONDecodeError:pass
        complete=bool(s and s.get('complete') and len(rows)==len(planned) and s['binary_sha256']==m['binary_sha256'])
    out=OUT/label;out.mkdir(exist_ok=False)
    (out/'failure-inventory.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=True)+'\n' for x in failed))
    with (out/'failure-groups.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['family','status','diagnostic_category','reason','exact_stderr','scenarios'])
        for k,n in sorted(groups.items()):w.writerow([*k,n])
    for stats in allstats.values():stats['not_run']=stats['planned']-stats['observed']
    total=collections.Counter(r['status'] for r in rows)
    result=dict(campaign_job='1j72d50wih',complete=complete,planned=len(planned),observed=len(rows),not_run=len(planned)-len(rows),statuses=dict(total),binary_sha256=m['binary_sha256'],manifest_sha256=sha(D/'manifest.json'),snapshot_ledger_sha256=hashlib.sha256(b'\n'.join(lines)+b'\n').hexdigest(),families={k:dict(v) for k,v in sorted(allstats.items())},diagnostic_classification='Observed symptom categories, not independently verified root causes')
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    (out/'results.snapshot.jsonl').write_bytes(b'\n'.join(lines)+b'\n')
    with (out/'family-summary.csv').open('w',newline='') as f:
        w=csv.writer(f);cols=['planned','observed','verified_vm_execution','frontend_parse_negative','fail','unverified','not_run'];w.writerow(['family']+cols)
        for fam,stats in sorted(allstats.items()):w.writerow([fam]+[stats[k] for k in cols])
    print(json.dumps({k:v for k,v in result.items() if k!='families'}),flush=True)
    return result
if __name__=='__main__':
    if sys.argv[1]=='snapshot':collect('snapshot-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()))
    else:
        pid=int(sys.argv[2])
        # The original runner remains solely responsible for execution.
        while not (D/'summary.json').exists():
            try:cmd=(pathlib.Path('/proc')/str(pid)/'cmdline').read_bytes()
            except FileNotFoundError:break
            if b'assigned_semantic_scope_baseline.py' not in cmd or b'agent4-full-assigned-scope-merge-baseline' not in cmd:break
            time.sleep(15)
        # Summary is small and written only at completion; avoid read/write race.
        time.sleep(2)
        result=collect('campaign-final' if (D/'summary.json').exists() else 'campaign-ended-incomplete')
        if not result['complete']:sys.exit(2)
