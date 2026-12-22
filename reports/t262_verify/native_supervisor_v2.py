#!/usr/bin/env python3
"""Independent supervisor for native reference-tier evidence, not JIT certification."""
import argparse, collections, concurrent.futures as cf, hashlib, json, os, pathlib, tempfile, time
import trusted_verify as base
P=pathlib.Path
def suite_digest(root):
    # pathlib.rglob does not follow a symlinked directory. Explicitly
    # enumerate test/harness roots as well to bind all original and helper
    # bytes for diagnostic suites with symlinked directory roots.
    files={p for p in root.rglob('*') if p.is_file()}
    for name in ('test','harness'):
        folder=root/name
        if not folder.is_dir():raise ValueError('missing suite directory: '+str(folder))
        files.update(p for p in folder.rglob('*') if p.is_file())
    h=hashlib.sha256()
    for p in sorted(files):
        h.update(str(p.relative_to(root)).encode()+b'\0'+bytes.fromhex(base.digest(p)))
    return h.hexdigest()

def plan(root):
    for p in sorted((root/'test').rglob('*.js')):
        rel=str(p.relative_to(root))
        if '_FIXTURE' in rel or p.name.startswith('.'):continue
        m=base.metadata(p.read_bytes())
        if m is None: raise ValueError('missing metadata: '+rel)
        f=set(m.get('flags',[]))
        modes=['module'] if 'module' in f else ['default'] if 'raw' in f or 'noStrict' in f else ['strict mode'] if 'onlyStrict' in f else ['default','strict mode']
        for mode in modes:yield rel,mode
def verdict(r,m,mode):
    f=set(m.get('flags',[]));n=m.get('negative') or {};phase=n.get('phase')
    if r.get('protocol')!=1 or r.get('audit_revision')!=2 or r.get('tier')!='reference_interpreter':return 'unverified','invalid_protocol'
    # Evidence must be a complete, strictly typed revision-2 report.
    for key in ('parse_completed','setup_completed','link_completed','evaluation_completed','async_helper_captured'):
        if type(r.get(key)) is not bool:return 'unverified','invalid_evidence_boolean'
    for key in ('assertions_entered','async_success','async_failure','queued_jobs','unhandled_rejections','unsupported_host_calls','printed_completion_markers'):
        if type(r.get(key)) is not int or r[key]<0:return 'unverified','invalid_evidence_counter'
    if r.get('phase') not in ('parse','setup','resolution','runtime') or r.get('outcome') not in ('success','error','incomplete'):
        return 'unverified','invalid_evidence_phase'
    if r['outcome']=='incomplete':return 'unverified','incomplete_evidence'
    if r['phase']!='parse' and not r['parse_completed']:return 'unverified','inconsistent_parse_evidence'
    if r['phase'] in ('runtime','resolution') and not r['setup_completed']:return 'unverified','inconsistent_setup_evidence'
    if mode=='module' and r['phase']=='runtime' and not r['link_completed']:return 'unverified','inconsistent_link_evidence'
    if r['outcome']=='error' and r['evaluation_completed']:return 'unverified','inconsistent_error_evidence'
    # The current host has no actual [[IsHTMLDDA]] exotic. Undefined is not
    # a substitute, even if an Annex B test happens to accept the result.
    if 'IsHTMLDDA' in m.get('features',[]):return 'unverified','unsupported_IsHTMLDDA'
    if 'cross-realm' in m.get('features',[]):return 'unverified','unsupported_independent_realm'
    if 'host-gc-required' in m.get('features',[]):return 'unverified','unsupported_host_gc'
    if 'source-phase-imports-module-source' in m.get('features',[]):return 'unverified','unsupported_module_source_host'
    if f & {'CanBlockIsFalse','CanBlockIsTrue'}:return 'unverified','unconfigured_agent_CanBlock'

    if r['phase']=='parse' and r['outcome']=='error':
        diagnostic=r.get('diagnostic') or ''
        if not isinstance(diagnostic,str):return 'unverified','invalid_parse_diagnostic'
        if any(t in diagnostic.lower() for t in ('internal:', 'nests too deeply','closed-world subset','not supported','not implemented')):
            return 'unverified','parser_capability_or_internal_limit'
    if r['unsupported_host_calls']:return 'unverified','unsupported_host'
    if r['unhandled_rejections']:return 'fail','unhandled_rejection'
    if r['phase']=='setup':return 'unverified','setup_error'
    # A known unexpected runtime failure must not be downgraded to
    # inconclusive merely because jobs remain in the queue. Negative
    # tests still require matching typed evidence and a drained queue.
    if r['async_failure']:return 'fail','async_failure'
    if n:
        if phase=='early':phase='parse'
        if r['outcome']!='error' or r['phase']!=phase:return 'fail','wrong_phase_or_no_error'
        if r['error_evidence'] not in ('parser_result','error_object_shape'):return 'unverified','untyped_error'
        if r['error_type']!=n.get('type'):return 'fail','wrong_error_type'
        if phase!='parse' and not r['setup_completed']:return 'unverified','missing_setup'
        if r['queued_jobs']:return 'unverified','pending_jobs'
        return 'pass','native_negative_evidence'
    if r['outcome']!='success':return 'fail','native_execution_error'
    if r['async_failure']:return 'fail','async_failure'
    if r['queued_jobs']:return 'unverified','pending_jobs'
    if not (r['parse_completed'] and r['setup_completed'] and r['evaluation_completed']):return 'unverified','incomplete_evidence'
    if mode=='module' and not r['link_completed']:return 'unverified','missing_link'
    if 'async' in f and not r['async_helper_captured']:return 'unverified','missing_async_helper_identity'
    if 'async' in f and r['async_success']!=1:return 'fail','async_completion_count'
    return 'pass','native_reference_completion'
def unique_json(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError('duplicate JSON key: '+k)
        out[k]=v
    return out

def assess(task,root,binary,timeout,tmp):
    rel,mode=task;p=root/rel;b=p.read_bytes();m=base.metadata(b);f=set(m.get('flags',[]));n=m.get('negative') or {}
    row=dict(file=rel,scenario=mode,source_sha256=base.sha(b),flags=sorted(f),negative=n)
    with tempfile.TemporaryDirectory(dir=tmp) as td:
        e=P(td)/'native.json'
        args=['--source',p,'--evidence',e]
        if mode=='module':args+=['--module']
        if mode=='strict mode':args+=['--strict']
        if n.get('phase') in ('parse','early'):args+=['--parse-only']
        elif 'raw' not in f:
            names=list(dict.fromkeys(['assert.js','sta.js']+(['doneprintHandle.js'] if 'async' in f else [])+list(m.get('includes',[]))))
            row['includes']={name:base.digest(root/'harness'/name) for name in names}
            for name in names:args+=['--include',root/'harness'/name]
        proc=base.run(binary,args,timeout,P(td))
        row['process']=base.evidence(proc)
        fault=base.fault(proc)
        if fault or proc['code']!=0:return row|dict(status='unverified',reason=fault or 'nonzero_exit')
        if not e.is_file():return row|dict(status='unverified',reason='missing_native_evidence')
        try:
            r=json.loads(e.read_text(),object_pairs_hook=unique_json);status,reason=verdict(r,m,mode)
        except (ValueError,KeyError,TypeError,AttributeError) as exc:return row|dict(status='unverified',reason='invalid_native_evidence',detail=str(exc))
        return row|dict(status=status,reason=reason,native=r,native_sha256=base.digest(e))
def main():
    a=argparse.ArgumentParser();a.add_argument('--root',type=P,required=True);a.add_argument('--binary',type=P,required=True);a.add_argument('--out',type=P,required=True);a.add_argument('--workers',type=int,default=10);a.add_argument('--timeout',type=float,default=10);a.add_argument('--limit',type=int);a=a.parse_args()
    assert 1<=a.workers<=12
    root=a.root.resolve();binary=a.binary.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);tmp=out/'work';tmp.mkdir()
    tasks=list(plan(root));tasks=tasks[:a.limit] if a.limit else tasks
    assert len(tasks)==len(set(tasks))
    bh=base.digest(binary);sh=suite_digest(root)
    manifest=dict(binary_sha256=bh,suite_sha256=sh,supervisor_sha256=base.digest(P(__file__)),helper_sha256=base.digest(P(base.__file__)),audit_revision=2,expected=len(tasks),tier='reference_interpreter',workers=a.workers)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'scenarios.jsonl').write_text(''.join(json.dumps(dict(file=f,scenario=s))+'\n' for f,s in tasks))
    counts=collections.Counter();reasons=collections.Counter();seen=set()
    def report(complete=False):
        data=manifest|dict(completed=len(seen),counts=dict(counts),reasons=dict(reasons),complete=complete)
        p=out/'summary.tmp';p.write_text(json.dumps(data,indent=2));p.replace(out/'summary.json');print(json.dumps(data),flush=True)
    report()
    with (out/'results.jsonl').open('w',buffering=1) as ledger,cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        it=iter(tasks);active={}
        def submit():
            t=next(it,None)
            if t:active[pool.submit(assess,t,root,binary,a.timeout,tmp)]=t
        for _ in range(a.workers):submit()
        last=time.monotonic()
        while active:
            done,_=cf.wait(active,timeout=5,return_when=cf.FIRST_COMPLETED)
            for fut in done:
                t=active.pop(fut);r=fut.result();assert t==(r['file'],r['scenario']) and t not in seen;seen.add(t)
                counts[r['status']]+=1;reasons[r['reason']]+=1;ledger.write(json.dumps(r,ensure_ascii=True)+'\n');submit()
            if time.monotonic()-last>=5:ledger.flush();report();last=time.monotonic()
        ledger.flush();os.fsync(ledger.fileno())
    assert seen==set(tasks) and base.digest(binary)==bh and suite_digest(root)==sh
    report(True)
if __name__=='__main__':main()
