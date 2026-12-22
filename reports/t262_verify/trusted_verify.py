#!/usr/bin/env python3
"""Independent conservative Test262 verifier. Never treats missing evidence as pass."""
import argparse, collections, concurrent.futures, hashlib, json, os, pathlib, re, signal, subprocess, tempfile, time
import yaml
P=pathlib.Path
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest(root):
    h=hashlib.sha256()
    for p in sorted(x for x in root.rglob('*') if x.is_file()):
        h.update(str(p.relative_to(root)).encode()+b'\0'+bytes.fromhex(digest(p)))
    return h.hexdigest()
def metadata(b):
    m=re.search(rb'/\*---(.*?)---\*/',b,re.S)
    return yaml.load(m[1],Loader=yaml.CSafeLoader) or {} if m else None
# Host functions not supplied by JX must not be emulated with a fake success.
HOST=b'''var $262 = {
 global: globalThis, destroy: function () {},
 evalScript: function (s) { return (0, eval)(s); },
 createRealm: function () { print("JX_AUDIT_HOST_UNSUPPORTED:createRealm"); throw new Error("JX host createRealm unsupported"); },
 detachArrayBuffer: typeof $262.detachArrayBuffer === "function" ? $262.detachArrayBuffer : function () { print("JX_AUDIT_HOST_UNSUPPORTED:detachArrayBuffer"); throw new Error("JX host detachArrayBuffer unsupported"); }
};\n'''
def run(binary,args,timeout,work):
    start=time.monotonic()
    with tempfile.TemporaryFile() as so,tempfile.TemporaryFile() as se:
        cmd=['prlimit','--as=3221225472','--core=0','--fsize=8388608','--',str(binary),*map(str,args)]
        env={k:v for k,v in os.environ.items() if not k.startswith('JX_')}
        try:
            p=subprocess.Popen(cmd,stdout=so,stderr=se,cwd=work,start_new_session=True,env=env)
        except OSError as e:return dict(code=None,timeout=False,stdout='',stderr=str(e),infra=True,ms=0)
        timed=False
        try:p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed=True
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()
        def read(f):
            size=os.fstat(f.fileno()).st_size;f.seek(0);b=f.read(131072)
            return b.decode('utf-8','replace'),size>len(b),sha(b)
        out,ot,oh=read(so);err,et,eh=read(se)
        return dict(code=p.returncode,timeout=timed,stdout=out,stderr=err,truncated=ot or et,stdout_bytes_sha256=oh,stderr_bytes_sha256=eh,ms=round((time.monotonic()-start)*1000,2))
def fault(r):
    if r.get('infra'):return 'spawn_error'
    if r['timeout']:return 'timeout'
    if r['code'] is None or r['code']<0:return 'signal_or_crash'
    if r.get('truncated'):return 'output_limit'
    if re.search(r'panicked at|memory allocation .* failed|out of memory|Cannot allocate memory|stack overflow|internal compiler error|lowered bytecode failed verification|no dominating def',r['stderr'],re.I):return 'host_failure'
    if r['code'] not in (0,1):return 'unexpected_exit'
    if re.search(r'^prlimit:',r['stderr'],re.M):return 'host_failure'
    return None
ERRORS=r'(?:SyntaxError|TypeError|ReferenceError|RangeError|EvalError|URIError|AggregateError|Test262Error|Error)'
def errtype(r,parse=False):
    if r['code']!=1:return None
    if parse:
        if re.search(r'^jx: \d+:\d+: ',r['stderr'],re.M):return 'SyntaxError'
        if re.search(r'^jx: SyntaxError:',r['stderr'],re.M):return 'SyntaxError'
        return None
    # Only terminal diagnostics; reject disagreement between execution tiers.
    lines=[l for l in r['stderr'].splitlines() if l.startswith('jx: ')]
    if len(lines)!=1:return None
    line=lines[0]
    names=re.findall(r'(?:^jx: |\| (?:interpreter|vm): |^jx: (?:interpreter|vm): )('+ERRORS+r'):',line)
    return names[0] if names and len(set(names))==1 else None
def evidence(r):return {k:v for k,v in r.items() if k not in ('stdout','stderr')}|{'stdout_sha256':sha(r['stdout'].encode()),'stderr_sha256':sha(r['stderr'].encode()),'stdout_tail':r['stdout'][-600:],'stderr_tail':r['stderr'][-1000:]}
def verdict_positive(r,async_):
    if fault(r):return 'fail',fault(r)
    if 'JX_AUDIT_HOST_UNSUPPORTED:' in r['stdout']:return 'unverified','unsupported_host_api'
    if r['code']!=0:return 'fail','nonzero_exit'
    if re.search(r'^Test262:AsyncTestFailure:',r['stdout'],re.M):return 'fail','async_failure'
    if async_ and r['stdout'].splitlines().count('Test262:AsyncTestComplete')!=1:return 'fail','missing_or_duplicate_async_completion'
    if re.search(r'^(?:jx:|Error:|Test262Error:)',r['stderr'],re.M):return 'fail','error_diagnostic'
    return 'pass','exit_and_protocol'
def overlay(root,rel,d):
    # Reproduce directory ancestry and relative imports; only the entry file
    # is rewritten. Every other file resolves to immutable snapshot bytes.
    cur=d; src=root
    parts=P(rel).parts[:-1]
    for part in parts:
        for f in src.iterdir():
            if f.name!=part:
                (cur/f.name).symlink_to(f,target_is_directory=f.is_dir())
        src=src/part;cur=cur/part;cur.mkdir()
    for f in src.iterdir():
        if f.name!=P(rel).name:
            (cur/f.name).symlink_to(f,target_is_directory=f.is_dir())
    return cur/P(rel).name
def assess(task,root,binary,timeout,tmp):
    rel,scenario=task; original=(root/rel).read_bytes()
    try:m=metadata(original)
    except Exception as e:return dict(file=rel,scenario=scenario,source_sha256=sha(original),status='unverified',reason='invalid_metadata',detail=str(e))
    if m is None:return dict(file=rel,scenario=scenario,source_sha256=sha(original),status='unverified',reason='missing_metadata')
    flags=set(m.get('flags',[])); neg=m.get('negative') or {}; module='module' in flags; raw='raw' in flags; async_='async' in flags
    strict=b'"use strict";\n' if scenario=='strict mode' and not module else b''
    row=dict(file=rel,scenario=scenario,source_sha256=sha(original),flags=sorted(flags),negative=neg)
    def finish(status,reason,**kw):return row|dict(status=status,reason=reason,**kw)
    with tempfile.TemporaryDirectory(prefix='case-',dir=tmp) as td:
        d=P(td)
        entry=overlay(root,rel,d) if module or re.search(rb'\bimport\s*[.(]|\bimportValue\s*\(',original) else d/P(rel).name
        pre=d/'host-prelude.js';mode=['--module'] if module else []
        # Parse-negative tests must fail parsing the actual original source,
        # not a generated harness or a runtime throw.
        if neg.get('phase') in ('parse','early'):
            code=strict+original;entry.write_bytes(code);row['compiled_sha256']=sha(code)
            r=run(binary,mode+['--parse-only',entry],timeout,entry.parent);row['parse']=evidence(r)
            if fault(r):return finish('fail',fault(r))
            return finish('pass' if errtype(r,True)==neg.get('type') else 'fail','parse_phase_checked')
        includes=[] if raw else list(m.get('includes',[]))+['assert.js','sta.js']+(['doneprintHandle.js'] if async_ else [])
        try: header=b'' if raw else HOST+b''.join((root/'harness'/n).read_bytes()+b'\n' for n in includes)
        except OSError as e:return finish('unverified','missing_include',detail=str(e))
        marker='JX_AUDIT_COMPLETE_'+sha((rel+'\0'+scenario).encode())[:24]
        begin='JX_AUDIT_BEGIN_'+sha((scenario+'\0'+rel).encode())[:24]
        prefix=strict if module or raw else strict+header
        code=prefix+original
        assert code[len(prefix):]==original
        entry.write_bytes(code);assert entry.read_bytes()==code
        row.update(compiled_sha256=sha(code),original_offset=len(prefix),original_length=len(original),includes=includes,header_sha256=sha(header))
        args=mode+[entry]
        if module and not raw:
            pre.write_bytes(header);args=mode+['--prelude',pre,entry]
        if neg:
            # Parse original source independently, then execute the unmodified
            # test. Linking is not observable as a distinct JX CLI phase.
            parsefile=d/'parse-original.js';parsefile.write_bytes(strict+original)
            rp=run(binary,mode+['--parse-only',parsefile],timeout,entry.parent);row['parse']=evidence(rp)
            if fault(rp):return finish('fail',fault(rp))
            if rp['code']!=0:return finish('fail','unexpected_parse_failure')
            r=run(binary,args,timeout,entry.parent);row['execution']=evidence(r)
            if fault(r):return finish('fail',fault(r))
            if 'JX_AUDIT_HOST_UNSUPPORTED:' in r['stdout']:return finish('unverified','unsupported_host_api')
            if neg.get('phase')=='resolution' or module:return finish('unverified','module_error_phase_not_exposed')
            if neg.get('phase')!='runtime':return finish('unverified','unknown_negative_phase')
            if errtype(r)!=neg.get('type'):
                return finish('fail' if r['code']==0 or errtype(r) else 'unverified','runtime_error_type_mismatch_or_unclassified')
            if raw:return finish('unverified','raw_runtime_no_entry_witness')
            # Require the same error type after proving evaluation reached the
            # test body rather than failing in the host setup.
            probe=prefix+('\n;print("'+begin+'");\n').encode()+original
            entry.write_bytes(probe);row['witness_compiled_sha256']=sha(probe)
            rr=run(binary,args,timeout,entry.parent);row['witness']=evidence(rr)
            if fault(rr):return finish('unverified','runtime_witness_fault')
            if rr['stdout'].splitlines().count(begin)!=1 or errtype(rr)!=neg.get('type'):return finish('unverified','runtime_witness_disagreement')
            return finish('pass','runtime_error_type_and_entry_checked')
        r=run(binary,args,timeout,entry.parent);row['execution']=evidence(r)
        status,why=verdict_positive(r,async_)
        if status!='pass':return finish(status,why)
        if raw:return finish('unverified','raw_source_no_completion_witness')
        # Preserve original bytes and compare a second run with a completion
        # witness. Instrumentation-induced disagreement is not a pass.
        suffix=('\n;print("'+marker+'");\n').encode()
        done_marker='JX_AUDIT_DONE_'+sha((rel+'\0'+scenario+'\0done').encode())[:24]
        # Extra nonce is emitted only after the real $DONE callback returns.
        # Keep official harness and test source bytes unchanged in baseline.
        done_wrapper=(('\n;$DONE=(function(originalDone){return function(error){originalDone(error);if(!error)print("'+done_marker+'");};})($DONE);\n').encode()) if async_ else b''
        if module:
            probe=code+suffix
            if async_:
                pre.write_bytes(header+done_wrapper);row['witness_header_sha256']=sha(header+done_wrapper)
        else:
            probe=prefix+done_wrapper+original+suffix
        entry.write_bytes(probe);assert entry.read_bytes()==probe
        row['witness_compiled_sha256']=sha(probe)
        rr=run(binary,args,timeout,entry.parent);row['witness']=evidence(rr)
        st,reason=verdict_positive(rr,async_)
        if st!='pass':return finish('unverified','instrumented_run_disagreement',detail=reason)
        if rr['stdout'].splitlines().count(marker)!=1:return finish('unverified','missing_or_duplicate_execution_witness')
        if async_ and rr['stdout'].splitlines().count(done_marker)!=1:return finish('unverified','missing_or_duplicate_done_callback_witness')
        # A synchronous flag does not prove promises were drained. Without a
        # native rejection tracker, obvious asynchronous code is quarantined.
        # This is conservative, not a complete static analysis.
        if not async_ and re.search(rb'\b(?:async|await|Promise|queueMicrotask)\b|\.then\s*\(|\bimport\s*\(',original):
            return finish('unverified','sync_test_async_effects_not_certified')
        return finish('pass','original_and_completion_witness_agree')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=P,required=True);ap.add_argument('--jx',type=P,required=True);ap.add_argument('--out',type=P,required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--timeout',type=float,default=5);ap.add_argument('--limit',type=int);a=ap.parse_args()
    root=a.root.resolve();binary=a.jx.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);tmp=out/'work';tmp.mkdir(exist_ok=True)
    if not 1<=a.workers<=3:ap.error('workers must be 1..3')
    if (out/'results.jsonl').exists():ap.error('output already exists; choose new directory')
    bh=digest(binary);sh=manifest(root); tasks=[];unknown=[]
    for p in sorted((root/'test').rglob('*.js')):
        rel=str(p.relative_to(root))
        if '_FIXTURE' in rel or p.name.startswith('.'):continue
        try:m=metadata(p.read_bytes())
        except Exception as e:unknown.append(dict(file=rel,error=str(e)));m={}
        if m is None:unknown.append(dict(file=rel,error='no metadata'));m={}
        f=set(m.get('flags',[]))
        if 'onlyStrict' not in f:tasks.append((rel,'default'))
        if 'noStrict' not in f and 'raw' not in f:tasks.append((rel,'strict mode'))
    if a.limit:tasks=tasks[:a.limit]
    meta=dict(binary=str(binary),binary_sha256=bh,suite_sha256=sh,runner_sha256=digest(P(__file__)),expected=len(tasks),metadata_unverified=unknown,timeout=a.timeout,workers=a.workers)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    counts=collections.Counter(); reasons=collections.Counter(); seen=set()
    def report(complete=False):
        summary=dict(expected=len(tasks),completed=sum(counts.values()),counts=dict(counts),reasons=dict(reasons),complete=complete,binary_sha256=bh,suite_sha256=sh,metadata_unverified=len(unknown))
        p=out/'summary.tmp';p.write_text(json.dumps(summary,indent=2));p.replace(out/'summary.json')
        print(json.dumps(summary),flush=True)
    (out/'scenarios.jsonl').write_text(''.join(json.dumps(dict(file=f,scenario=sc))+'\n' for f,sc in tasks))
    print('START',len(tasks),'scenarios',flush=True)
    with (out/'results.jsonl').open('w') as ledger, concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        # Bounded windows prevent queuing the entire suite into memory.
        for i in range(0,len(tasks),128):
            for row in pool.map(lambda t: assess(t,root,binary,a.timeout,tmp),tasks[i:i+128]):
                ident=(row['file'],row['scenario']);assert ident not in seen;seen.add(ident)
                counts[row['status']]+=1;reasons[row['reason']]+=1;ledger.write(json.dumps(row,ensure_ascii=True)+'\n')
            ledger.flush();report()
    assert seen==set(tasks)
    if digest(binary)!=bh or manifest(root)!=sh:raise SystemExit('IMMUTABILITY FAILURE: results invalid')
    report(True)
if __name__=='__main__':main()
