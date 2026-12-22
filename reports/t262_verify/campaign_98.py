#!/usr/bin/env python3
"""Live-main compatibility campaign with an exact full-audit stop condition.
No source worktrees, test edits, resets, skipped scenarios or fabricated passes.
The existing on-server coding agent is used for bounded, sequential source work.
"""
import collections, hashlib, json, os, pathlib as P, re, shutil, subprocess as S, sys, time
from full_bounded import digest, atomic
ROOT=P.Path('/home/kumarr/extraction/dataset/data/ky-jit/ir').resolve()
SUITE=P.Path('/home/azureuser/dataset/test262').resolve()
HARNESS=P.Path('/tmp/jx-test262-official').resolve()
OUT=P.Path('/mnt/temp/jx-98pct-campaign-20261125')
VERIFY=ROOT/'reports/t262_verify'
BASE=P.Path('/mnt/temp/jx-test262-round2-candidate18-20261124')
FIRST=OUT/'jx-initial'
TOTAL=104193
BASE_PASS=95056
TARGET=102110
ENV=dict(os.environ,PATH='/root/.cargo/bin:'+os.environ['PATH'],CARGO_HOME='/root/.cargo',RUSTUP_HOME='/root/.rustup',CARGO_TARGET_DIR='/mnt/temp/cargo-target',CARGO_BUILD_JOBS='1',CARGO_INCREMENTAL='0',NODE_OPTIONS='--max-old-space-size=768')
CHECKSUMS={'fib':'832040','mandelbrot':'97350000','spectral':'0','fannkuch':'-29539','nbody':'-5902'}
GROUPS=[
 ('buffers', ['built-ins/TypedArray','built-ins/TypedArrayConstructors','built-ins/ArrayBuffer','built-ins/SharedArrayBuffer','built-ins/DataView','staging/sm/TypedArray'], 'Integer-indexed exotic semantics, resizable/detached buffer witnesses, BigInt coercion, DataView getters/setters, typed-array species and constructor ordering. Own typed_arrays.rs, buffer_views.rs, runtime/buffer.rs and narrow property dispatch. The original adapter has a known detach bridge limitation; do not count or fake host-only fixes.'),
 ('intl', ['intl402/DateTimeFormat','intl402/NumberFormat','intl402/DurationFormat','intl402/DisplayNames','intl402/Locale','intl402/Intl'], 'Complete real ICU4X-backed ECMA-402 behavior; fix the new DateTimeFormat implementation, resolved options and range/parts formatting, locale availability, number/currency/unit formatting and duration parts. Use pinned CLDR/ICU data, no hardcoded test answers.'),
 ('temporal', ['built-ins/Temporal','intl402/Temporal'], 'Complete observable Temporal property and option conversion, calendar differences, timezone semantics and duration rounding through pinned temporal_rs/ICU. Preserve existing passing fast paths; no placeholder values.'),
 ('regexp_strings', ['built-ins/RegExp','annexB/built-ins/RegExp','built-ins/String','annexB/built-ins/String','staging/sm/RegExp','staging/sm/String'], 'Implement missing RegExp protocols and legacy statics, UTF-16 string/code-unit semantics and Unicode regex edge cases. Inspect current regexp_* modules and existing runtime regex dependencies. Preserve complexity bounds and exact errors.'),
 ('eval_scope', ['language/eval-code','annexB/language','language/statements/with','language/expressions/compound-assignment','language/expressions/optional-chaining'], 'Fix direct eval lexical/variable environments, strict inheritance, Annex B block functions, super/new.target/arguments, with and unscopables, reference evaluation order. Coordinate narrow parser/lowering edits; no optimization bypass for all JS.'),
 ('modules', ['language/module-code','language/expressions/dynamic-import','language/import','language/expressions/import.meta','language/statements/using','language/statements/await-using','staging/explicit-resource-management'], 'Complete module linking/evaluation and async cycles, deferred/source-phase imports and real resource-management completions. Preserve live binding identity and failure caching; avoid interpreting fixture errors as success.'),
 ('classes', ['language/expressions/class','language/statements/class','language/computed-property-names/class','language/expressions/super','staging/sm/class'], 'Implement remaining class/private method and brand semantics, static blocks and inherited constructor/prototype behavior. Do not edit the synchronous-generator VM files being handled by an existing worker. For async generator class methods, coordinate with any active owners before modifying shared runtime.'),
 ('objects', ['built-ins/Object','built-ins/Reflect','built-ins/Proxy','built-ins/Function','language/expressions/object','built-ins/Symbol'], 'Fix descriptors, proxy invariants, prototype receiver identity, Function/bound function semantics, property key ordering and symbol behavior. Preserve ordinary own-data fast paths guarded by descriptor/prototype conditions.'),
 ('collections', ['built-ins/Set','built-ins/Map','built-ins/WeakMap','built-ins/WeakSet','built-ins/Iterator','built-ins/Array','staging/sm/Iterator'], 'Complete real iterator/collection protocols, Set algebra and observable iterator close/species ordering. Preserve dense array and collection fast paths, no arbitrary skip.'),
 ('async', ['language/expressions/async-generator','language/statements/async-generator','language/expressions/async-function','language/statements/async-function','language/expressions/await','language/expressions/async-arrow-function','built-ins/AsyncGeneratorPrototype','built-ins/Promise'], 'Fix remaining async continuation and delegation semantics, Promise jobs, awaits and finally/unwind. Inspect existing active agents; do not overwrite their files or edit sync_generator.rs or src/vm/ops_async.rs while the synchronous generator owner is active.'),
 ('staging', ['staging/sm/extensions','staging/sm/Function','staging/sm/Object','staging/sm/Array','staging/sm/strict','staging/sm/Number','staging/sm/Proxy'], 'Investigate the remaining staging compatibility failures, fix general ECMAScript semantics and preserve ordinary optimized paths. Do not implement nonstandard features by test-specific checks.'),
 ('parser', ['language/identifiers','language/literals','language/expressions/assignment','language/expressions/assignmenttargettype','language/statements/for-of','language/statements/for-await-of','language/statements/for-in'], 'Fix grammar/early errors, identifier escapes and strict/module goals, destructuring/iterator evaluation order with real semantic checks. Preserve script/eval goal separation and syntax error types.'),
 ('realms', ['built-ins/ShadowRealm','built-ins/Atomics','built-ins/SharedArrayBuffer','built-ins/WeakRef','built-ins/FinalizationRegistry'], 'Implement actual realm-local globals/intrinsics and callable wrapping/isolation; real agent/shared-memory semantics only if supported by architectural contracts. Never fake isolation, GC, agents, waits, or host functionality. Prefer smaller independent correctness fixes over pretending full implementation.'),
]
def emit(*args):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*args,flush=True)
def state(**kw):
    p=OUT/'state.json';data=json.loads(p.read_text()) if p.exists() else {}
    data.update(kw,updated=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic(p,data)
def run(args,log,timeout=None,check=True):
    emit('RUN',args[0],str(log))
    import signal
    with open(log,'a') as f:
        p=S.Popen([str(x) for x in args],cwd=ROOT,env=ENV,stdout=f,stderr=S.STDOUT,start_new_session=True)
        try:p.wait(timeout=timeout)
        except (S.TimeoutExpired,KeyboardInterrupt):
            try:os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:p.wait(timeout=10)
            except S.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()
            raise
    if check and p.returncode:raise RuntimeError(f'exit {p.returncode}: {log}')
    return p.returncode
def integrity():
    h=hashlib.sha256()
    # Include all tracked fixture bytes, not merely executable test files.
    names=S.check_output(['git','-C',str(SUITE),'ls-files','-z']).split(b'\0')
    for n in names:
        if not n:continue
        p=SUITE/os.fsdecode(n)
        if p.is_file():h.update(n+b'\0'+bytes.fromhex(digest(p)))
    for p in [VERIFY/'full_bounded_98.py',VERIFY/'compare_audit.py',VERIFY/'campaign_98.py',BASE/'summary.json',BASE/'failed.json',HARNESS/'package-lock.json',HARNESS/'node_modules/eshost/lib/agents/jx.js',HARNESS/'node_modules/eshost/lib/dependencies.js']:
        if p.exists():h.update(str(p).encode()+bytes.fromhex(digest(p)))
    return h.hexdigest()
def oom_events():
    for line in P.Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            p=P.Path('/sys/fs/cgroup'+line.split('::',1)[1])/'memory.events'
            return {k:int(v) for k,v in (r.split() for r in p.read_text().splitlines())} if p.exists() else {}
    return {}
def check_env():
    if shutil.disk_usage(OUT).free<15*1024**3:raise RuntimeError('free disk below 15 GiB')
    ev=oom_events()
    if ev.get('oom',0)>OOM_START.get('oom',0) or ev.get('oom_kill',0)>OOM_START.get('oom_kill',0):raise RuntimeError('campaign cgroup OOM event')
    if integrity()!=INTEGRITY:raise RuntimeError('suite, fixture, harness, baseline or audit script changed; refusing credit')
def build(n):
    check_env()
    run(['git','diff','--check','--','src','Cargo.toml'],OUT/f'diffcheck-{n}.log')
    run(['/root/.cargo/bin/cargo','build','--offline','--bin','jx'],OUT/f'build-{n}.log',timeout=900)
    b=OUT/f'jx-{n}';tmp=b.with_suffix('.partial')
    S.run(['cp','--reflink=auto','/mnt/temp/cargo-target/debug/jx',str(tmp)],check=True)
    tmp.replace(b)
    emit('FROZEN',b,digest(b))
    return b
def rows(d):
    out={}
    for p in sorted(d.glob('[0-9]*.json')):
        for r in json.loads(p.read_text()):
            k=(r['file'],r['scenario'])
            if k in out:raise RuntimeError('duplicate scenario')
            err=r.get('rawResult',{}).get('stderr','') or ''
            out[k]=bool(r['result']['pass'] and not re.search(r'JX terminated by|Received unexpected signal|memory allocation of .* failed|out of memory|Cannot allocate memory|JX exited with code',err,re.I))
    return out
def audit(binary,n):
    check_env()
    out=OUT/f'audit-{n}'
    state(status='full-audit',candidate=str(binary),audit=str(out),round=n)
    run([sys.executable,VERIFY/'full_bounded_98.py','--jx',binary,'--out',out,'--threads','1','--parallel-shards','5'],OUT/f'audit-{n}.log',timeout=10800)
    d=json.loads((out/'summary.json').read_text());m=d['meta'];bm=BASE_SUMMARY['meta']
    if not d['complete'] or d['counts']['executions']!=TOTAL or d['counts']['passed']+d['counts']['failed']!=TOTAL:raise RuntimeError('incomplete audit')
    for k in ['suite_sha256','suite_commit','harness_sha256','package_lock_sha256','timeout','as_kib','files']:
        if m[k]!=bm[k]:raise RuntimeError('audit changed '+k)
    if m['binary_sha256']!=digest(binary):raise RuntimeError('binary hash changed')
    allocation_aborts=[]
    for shard in out.glob('[0-9]*.json'):
        for row in json.loads(shard.read_text()):
            err=row.get('rawResult',{}).get('stderr','') or ''
            if re.search(r'memory allocation of .* failed|Cannot allocate memory|JX terminated by signal (?:6|9)|Received unexpected signal',err,re.I):
                allocation_aborts.append([row['file'],row['scenario'],err[-500:]])
    atomic(out/'allocation_abort_review.json',allocation_aborts)
    current=rows(out)
    if current.keys()!=BASE_ROWS.keys() or len(current)!=TOTAL:raise RuntimeError('scenario identity mismatch')
    gains=sum(v and not BASE_ROWS[k] for k,v in current.items());regress=sum(not v and BASE_ROWS[k] for k,v in current.items())
    passed=d['counts']['passed']
    if sum(current.values())!=passed or gains-regress!=passed-BASE_PASS:raise RuntimeError('audit tally mismatch')
    check_env()
    state(last_complete_audit=str(out),passed=passed,failed=TOTAL-passed,net_gain=passed-BASE_PASS,gained=gains,regressed=regress,remaining=max(0,TARGET-passed),rate=passed/TOTAL*100,oom_events=oom_events(),allocation_abort_review=len(allocation_aborts))
    emit('AUDIT',n,'passed',passed,'net',passed-BASE_PASS,'gained',gains,'regressions',regress)
    return out,passed
def benchmark(binary):
    import statistics
    base=P.Path(BASE_SUMMARY['meta']['binary'])
    if digest(base)!=BASE_SUMMARY['meta']['binary_sha256']:raise RuntimeError('baseline binary changed')
    results=[]
    for k,expect in CHECKSUMS.items():
        times=[[],[]]
        for rep in range(8):
            for i in ([0,1] if rep%2==0 else [1,0]):
                start=time.perf_counter()
                p=S.run([str([base,binary][i]),str(ROOT/'bench/jx'/f'{k}.js')],cwd=ROOT,env=ENV,capture_output=True,text=True,timeout=60)
                if p.returncode or p.stdout.strip()!=expect:raise RuntimeError(f'kernel mismatch: {k} {i} {p.stdout[:200]} {p.stderr[:200]}')
                if rep:times[i].append(time.perf_counter()-start)
        a,b=map(statistics.median,times)
        results.append(dict(kernel=k,baseline_ms=a*1000,candidate_ms=b*1000,ratio=b/a,checksum=expect))
    atomic(OUT/'benchmarks.json',results)
    return results
def agent(group,audit_dir,n,index,repair=False):
    key,prefixes,task=group
    prompt=f"""Continue JX/Kyvelix Test262 development directly in LIVE main {ROOT}. Read {ROOT/'AGENTS.md'} and /home/kumarr/extraction/dataset/BASELINE.md; architecture frozen, no SPP/UDDP changes.
This campaign target is 102,110 of 104,193 official scenarios (at least 98%, 7,054 net above 95,056). Latest full audited failures: {audit_dir/'failed.json'}. Your specific scope: {key}: {task}
Use the actual failure diagnostics and spec algorithms; implement production-quality semantics in live src, not test-specific detection, no fake successes. Do not alter Test262, fixtures, adapter, runner, baseline, results, or campaign files. Do not create a separate source tree/worktree, reset/stash/commit broad changes, install packages, read secrets, access external services except existing model, or spawn background jobs/agents. Preserve concurrent edits and inspect active owners. The existing long-running synchronous generator worker owns sync_generator.rs and VM async/generator code; do not modify these or any other actively owned files. Do not edit files owned by a different active worker. Narrowly anchored edits only. Use existing pinned dependencies. Keep optimized paths with explicit guards.
Build with CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 and existing shared target. Use memory-bounded targeted tests (max 2 harness workers, 3GB address space per JS child, 10s timeout). Compare affected complete groups, including prior passes, using {VERIFY/'compare_audit.py'} --audit {audit_dir} --candidate <frozen-executable> --out /mnt/temp/jx-98pct-agent-{n}-{index} --threads 2 {' '.join(prefixes)}. Do not rewrite verification scripts. Run five kernel checksum probes. Fix all regressions you introduce. Work on actual code and conclude with the changed files, exact tested counts, and remaining blockers. No web search is needed; local sources, pinned crate documentation and tests are sufficient.
{"REPAIR BUILD/REGRESSIONS FIRST. Read recent campaign build/test logs in "+str(OUT)+"; fix only the current errors with narrow edits." if repair else "Prioritize substantial independent failure groups; do not stop after a superficial stub."}
"""
    model='litellm/step5-kybro' if (n+int(str(index).split("-")[0]))%2 else 'litellm/mistral-kybro'
    state(status='coding',round=n,group=key,model=model,agent_log=str(OUT/f'agent-{n}-{index}.log'))
    try:return run(['/usr/bin/opencode','run','--model',model,prompt],OUT/f'agent-{n}-{index}.log',timeout=2700,check=False)
    except S.TimeoutExpired:
        emit('Agent timed out; retaining edits for verification',key);return 124
def main():
    global INTEGRITY,OOM_START,BASE_SUMMARY,BASE_ROWS
    OUT.mkdir(parents=True,exist_ok=True)
    BASE_SUMMARY=json.loads((BASE/'summary.json').read_text())
    assert BASE_SUMMARY['complete'] and BASE_SUMMARY['counts']['executions']==TOTAL and BASE_SUMMARY['counts']['passed']==BASE_PASS
    BASE_ROWS=rows(BASE);assert len(BASE_ROWS)==TOTAL and sum(BASE_ROWS.values())==BASE_PASS
    INTEGRITY=integrity();OOM_START=oom_events()
    state(status='waiting-for-inflight-build-and-audit',target=TARGET,total=TOTAL,baseline=BASE_PASS,remaining=TARGET-BASE_PASS,integrity_sha256=INTEGRITY)
    # Respect the already running immutable full19 and DateTimeFormat build.
    for _ in range(1800):
        active=any(S.run(['systemctl','is-active','--quiet',u],stdout=S.DEVNULL,stderr=S.DEVNULL).returncode==0 for u in ['jx-next4k-campaign-20261125.service','jx-next5k-build35-20261125.service','jx-next5k-build35b-20261125.service','jx-next5k-build35c-20261125.service','jx-next5k-compare35-20261125.service'])
        if not active:break
        time.sleep(5)
    else:raise RuntimeError('existing audit/build did not finish')
    check_env()
    b=build('initial')
    audit_dir,passed=audit(b,'initial')
    best=passed;stale=0;attempts=collections.Counter();n=1
    while True:
        if passed>=TARGET:
            aborts=json.loads((audit_dir/'allocation_abort_review.json').read_text())
            if aborts:
                raise RuntimeError(f'target score reached but {len(aborts)} allocation/signal diagnostics require review')
            state(status='acceptance-checks',passed=passed)
            bench=benchmark(b)
            check_env()
            if any(x['ratio']>1.05 for x in bench):raise RuntimeError('98% score reached; >5% median kernel slowdown requires review')
            state(status='target-reached',accepted_binary=str(b),binary_sha256=digest(b),benchmarks=bench)
            emit('TARGET REACHED',passed,'/',TOTAL,'net',passed-BASE_PASS)
            return
        failures=json.loads((audit_dir/'failed.json').read_text())
        def score(g):
            key,prefixes,_=g
            count=sum(any(x['file']=='test/'+p or x['file'].startswith('test/'+p+'/') for p in prefixes) for x in failures)
            return count/(1+attempts[key]),count
        selected=sorted(GROUPS,key=score,reverse=True)[:3]
        for i,g in enumerate(selected):
            if score(g)[1]==0:continue
            check_env();attempts[g[0]]+=1
            rc=agent(g,audit_dir,n,i)
            emit('Agent result',g[0],rc)
            check_env()
            # Build after each scoped patch, so an unfinished phase cannot
            # silently contaminate every subsequent task.
            try:b=build(f'{n}-{i}')
            except (RuntimeError,S.TimeoutExpired):
                agent(g,audit_dir,n,f'{i}-repair',repair=True)
                b=build(f'{n}-{i}-repair')
        audit_dir,passed=audit(b,n)
        if passed>best:best=passed;stale=0
        else:stale+=1
        if stale>=3:raise RuntimeError('three complete audit cycles without improvement; model or source requires manual intervention')
        n+=1
if __name__=='__main__':
    try:main()
    except BaseException as e:
        OUT.mkdir(parents=True,exist_ok=True)
        state(status='blocked',blocker=str(e),oom_events=oom_events())
        emit('BLOCKED',repr(e));raise
