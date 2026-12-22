#!/usr/bin/env python3
"""Run exact official Test262 scenarios in strict JX-VM only; report failures conservatively.
No AST/hybrid fallback, no result rewriting, no unsupported-feature pass credit.
Parse negatives are separately labeled frontend-only, not VM executions.
"""
import argparse, collections, concurrent.futures, hashlib, importlib.util, json, pathlib, sys, time
P=pathlib.Path
s=P(__file__).resolve().parents[1]/'tier_audit/strict_vm_test262_replay.py'
spec=importlib.util.spec_from_file_location('strict_vm_test262_replay',s)
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
m.trusted.run=m.vm_run

def classify(r):
    reason=r.get('reason','')
    if r['status']=='pass':
        return 'frontend_parse_negative' if reason=='frontend_parse_negative' else 'verified_vm_execution'
    if r['status']=='unverified':
        return 'unsupported_host_api' if reason=='unsupported_host_api' else 'unverified'
    if 'timeout' in reason:return 'timeout'
    if reason in ('signal_or_crash','host_failure','output_limit','unexpected_exit','spawn_error'):
        return 'crash_or_infrastructure'
    if r.get('negative',{}).get('phase') in ('parse','early'):
        return 'syntax_frontend_mismatch'
    if reason in ('unexpected_parse_failure','parse_phase_checked'):
        return 'syntax_frontend_mismatch'
    return 'runtime_or_harness_failure_pending_reproduction'

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--binary',type=P,required=True);a.add_argument('--root',type=P,required=True)
    a.add_argument('--out',type=P,required=True);a.add_argument('--workers',type=int,default=1)
    a.add_argument('--timeout',type=float,default=2.0);a.add_argument('--limit',type=int,default=0)
    args=a.parse_args()
    if args.workers not in (1,2):a.error('workers must be 1 or 2')
    m.controls()
    root=args.root.resolve(); binary=args.binary.resolve()
    tasks=[];errors=[];files=[]
    for p in sorted((root/'test').rglob('*.js')):
        rel=str(p.relative_to(root))
        if '_FIXTURE' in rel or p.name.startswith('.'):continue
        try:meta=m.trusted.metadata(p.read_bytes())
        except Exception as exc:errors.append({'file':rel,'error':str(exc)});continue
        if meta is None:errors.append({'file':rel,'error':'missing frontmatter'});continue
        files.append(rel); flags=set(meta.get('flags',[]))
        if 'onlyStrict' not in flags:tasks.append((rel,'default'))
        if 'noStrict' not in flags and 'raw' not in flags:tasks.append((rel,'strict mode'))
    discovery=len(tasks)
    if args.limit:tasks=tasks[:args.limit]
    if args.out.exists():a.error('output directory exists')
    args.out.mkdir(parents=True);work=args.out/'work';work.mkdir()
    sha=m.trusted.digest;bh=sha(binary);sh=m.trusted.manifest(root)
    manifest={'binary':str(binary),'binary_sha256':bh,'test262_root':str(root),'suite_sha256':sh,'runner_sha256':sha(P(__file__)),'strict_verifier_sha256':sha(s),'trusted_runner_sha256':sha(m.TRUSTED),'discovered_scenarios':discovery,'planned':len(tasks),'discovered_files':len(files),'metadata_errors':errors,'timeout_seconds':args.timeout,'workers':args.workers}
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (args.out/'scenarios.jsonl').write_text(''.join(json.dumps({'file':r,'scenario':scenario})+'\n' for r,scenario in tasks))
    counts=collections.Counter();reasons=collections.Counter();cats=collections.Counter();start=time.monotonic()
    def checkpoint(complete):
        obj={'complete':complete,'discovered_scenarios':discovery,'planned':len(tasks),'completed':sum(counts.values()),'counts':dict(counts),'reasons':dict(reasons),'classifications':dict(cats),'binary_sha256':bh,'elapsed_seconds':round(time.monotonic()-start,2)}
        temp=args.out/'summary.tmp';temp.write_text(json.dumps(obj,indent=2));temp.replace(args.out/'summary.json')
    def one(task):
        try:row=m.trusted.assess(task,root,binary,args.timeout,work)
        except BaseException as exc:
            row={'file':task[0],'scenario':task[1],'source_sha256':sha(root/task[0]),'status':'unverified','reason':'runner_exception','runner_exception':str(exc)}
        row['raw_status']=row['status'];row['raw_reason']=row['reason']
        row['status'],row['reason']=m.certify(row)
        row['classification']=classify(row)
        return row
    checkpoint(False)
    with (args.out/'results.jsonl').open('x',buffering=1) as out,concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i in range(0,len(tasks),128):
            for r in pool.map(one,tasks[i:i+128]):
                out.write(json.dumps(r,ensure_ascii=True)+'\n')
                counts[r['status']]+=1;reasons[r['reason']]+=1;cats[r['classification']]+=1
            checkpoint(False)
            if i%1024==0:print('PROGRESS',sum(counts.values()),'/',len(tasks),dict(counts),flush=True)
    if sha(binary)!=bh or m.trusted.manifest(root)!=sh:raise RuntimeError('binary or official test262 source changed')
    checkpoint(True)
    print('COMPLETE',json.dumps(dict(counts=counts,categories=cats)),flush=True)
if __name__=='__main__':main()
