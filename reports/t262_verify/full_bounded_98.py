#!/usr/bin/env python3
"""Run every official Test262 scenario in bounded shards, with exact IDs.
Run this inside a memory-limited systemd unit. Never modifies suite or harness.
A completed shard is reusable only with the same binary, harness and suite.
"""
import argparse, collections, hashlib, json, os, pathlib as P, re, resource, subprocess as S, sys, time
import yaml
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=True,indent=2))
    tmp.replace(p)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--jx',required=True,type=P.Path)
    ap.add_argument('--out',required=True,type=P.Path)
    ap.add_argument('--root',type=P.Path,default=P.Path('/home/azureuser/dataset/test262'))
    ap.add_argument('--harness',type=P.Path,default=P.Path('/tmp/jx-test262-official'))
    ap.add_argument('--threads',type=int,default=3)
    ap.add_argument('--parallel-shards',type=int,default=1)
    ap.add_argument('--timeout',type=int,default=10000)
    ap.add_argument('--max-files',type=int,default=350)
    ap.add_argument('--as-kib',type=int,default=3000000)
    a=ap.parse_args()
    if not 1<=a.threads<=3:ap.error('use 1-3 workers')
    if not 1<=a.parallel_shards<=5 or a.threads*a.parallel_shards>5:ap.error('maximum 5 simultaneous harness workers')
    root=a.root.resolve();out=a.out.resolve();binary=a.jx.resolve();harness=a.harness.resolve()
    out.mkdir(parents=True,exist_ok=True)
    files=sorted(p for p in (root/'test').rglob('*.js') if p.is_file() and not p.name.startswith('.') and '_FIXTURE' not in str(p.relative_to(root)))
    binary_stat=binary.stat()
    groups=collections.defaultdict(list)
    suite=hashlib.sha256()
    for p in files:
        rel=p.relative_to(root).as_posix();data=p.read_bytes()
        suite.update(rel.encode()+b'\0'+hashlib.sha256(data).digest())
        groups[str(p.parent.relative_to(root))].append(rel)
    for p in sorted((root/'harness').rglob('*.js')):
        suite.update(str(p.relative_to(root)).encode()+b'\0'+bytes.fromhex(digest(p)))
    adapter=harness/'node_modules/eshost/lib/agents/jx.js'
    lock=harness/'package-lock.json'
    meta=dict(binary=str(binary),binary_sha256=digest(binary),suite_sha256=suite.hexdigest(),suite_commit=S.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),harness_sha256=digest(adapter),package_lock_sha256=digest(lock) if lock.exists() else None,threads=a.threads,timeout=a.timeout,max_files=a.max_files,as_kib=a.as_kib,files=len(files))
    if a.parallel_shards>1:meta['parallel_shards']=a.parallel_shards
    rels=[p.relative_to(root).as_posix() for p in files]
    heavy=[r for r in rels if r.startswith('test/built-ins/RegExp/property-escapes/generated/')]
    normal=[r for r in rels if not r.startswith('test/built-ins/RegExp/property-escapes/generated/')]
    shards=[heavy[i:i+12] for i in range(0,len(heavy),12)]+[normal[i:i+a.max_files] for i in range(0,len(normal),a.max_files)]
    assert collections.Counter(r for sh in shards for r in sh)==collections.Counter(rels)
    meta['shard_plan_sha256']=hashlib.sha256(json.dumps(shards,separators=(',',':')).encode()).hexdigest()
    mp=out/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=meta:raise SystemExit('manifest mismatch; choose a new output directory')
    atomic(mp,meta)
    wrapper=out/'jx-limited'
    import shlex
    wrapper.write_text('#!/bin/sh\nulimit -c 0\nulimit -v '+str(a.as_kib)+'\nexec '+shlex.quote(str(binary))+' "$@"\n')
    wrapper.chmod(0o755)
    total=collections.Counter()
    failed=[]
    seen=set()
    def read_shard(path,paths):
        rows=json.loads(path.read_text())
        expected=set()
        for rel in paths:
            src=(root/rel).read_text(errors='replace')
            m=re.search(r'/\*---(.*?)---\*/',src,re.S)
            flags=set((yaml.safe_load(m[1]) or {}).get('flags',[])) if m else set()
            if 'onlyStrict' not in flags:expected.add((rel,'default'))
            if 'noStrict' not in flags and 'raw' not in flags:expected.add((rel,'strict mode'))
        actual=set()
        c=collections.Counter()
        for row in rows:
            rel=(harness/row['file']).resolve().relative_to(root).as_posix()
            ident=(rel,row['scenario'])
            if ident in actual or ident in seen:raise ValueError('duplicate scenario '+repr(ident))
            actual.add(ident)
            r=row['result'];raw=row.get('rawResult',{})
            diagnostic=str(r.get('message',''))
            stderr=raw.get('stderr','') or ''
            # A crash cannot be evidence of successful JS negative semantics.
            host_failure=bool(re.search(r'JX terminated by|Received unexpected signal|memory allocation of .* failed|out of memory|Cannot allocate memory|JX exited with code',stderr,re.I))
            if host_failure:c['host_failure']+=1
            if raw.get('timeout') or diagnostic=='Test timed out':c['timeout']+=1
            if r['pass'] and not host_failure:c['passed']+=1
            else:
                c['failed']+=1
                failed.append(dict(file=rel,scenario=row['scenario'],message=diagnostic,host_failure=host_failure))
        if actual!=expected:raise ValueError(f'scenario coverage mismatch missing={sorted(expected-actual)[:5]} extra={sorted(actual-expected)[:5]}')
        seen.update(actual)
        c['executions']=len(actual)
        return c
    print('MANIFEST',json.dumps(meta),'shards',len(shards),flush=True)
    # Independent shard processes, each with its own bounded host children.
    # Keep only a small window in flight and validate exact IDs on the main
    # thread. Existing serial manifests remain resumable without changes.
    from concurrent.futures import ThreadPoolExecutor,as_completed
    def execute_shard(ix):
        paths=shards[ix]
        path=out/f'{ix:05}.json';err=out/f'{ix:05}.stderr'
        if path.exists():return path
        tmp=path.with_suffix('.partial')
        cmd=[str(harness/'node_modules/.bin/test262-harness'),'--host-type','jx','--host-path',str(wrapper),'--test262-dir',str(root),'--includes-dir',str(root/'harness'),'--threads',str(a.threads),'--timeout',str(a.timeout),'--reporter','json','--reporter-keys','file,scenario,result,rawResult.stderr,rawResult.timeout',*[str(root/p) for p in paths]]
        with tmp.open('w') as f,err.open('w') as e:
            proc=S.run(cmd,cwd=harness,stdout=f,stderr=e,env={**os.environ,'NODE_OPTIONS':'--max-old-space-size=768'})
        if proc.returncode:raise RuntimeError(f'shard {ix} exited {proc.returncode}; partial retained, no credit')
        return tmp
    pool=ThreadPoolExecutor(max_workers=a.parallel_shards)
    pending={pool.submit(execute_shard,ix):ix for ix in range(len(shards))}
    for completed,future in enumerate(as_completed(pending),1):
        ix=pending[future];paths=shards[ix];read=future.result()
        path=out/f'{ix:05}.json'
        c=read_shard(read,paths)
        if read!=path:read.replace(path)
        total.update(c)
        summary=dict(meta=meta,completed_shards=completed,total_shards=len(shards),counts=dict(total),complete=completed==len(shards),max_rss_children_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        atomic(out/'summary.json',summary)
        atomic(out/'failed.json',failed)
        print(f'{completed}/{len(shards)} shard={ix} {paths[0]} {dict(c)} cumulative={dict(total)}',flush=True)
        st=binary.stat()
        if (st.st_ino,st.st_size,st.st_mtime_ns)!=(binary_stat.st_ino,binary_stat.st_size,binary_stat.st_mtime_ns):raise SystemExit('binary changed')
    pool.shutdown(wait=True)
    if digest(binary)!=meta['binary_sha256']:raise SystemExit('binary changed')
    if len({f for f,s in seen})!=len(files):raise SystemExit('file coverage mismatch')
    print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
