#!/usr/bin/env python3
"""Freeze actual accepted Agent2 Round54 strict VM Test262 cohort ledgers.
Do not reclassify baseline failures/unverified as passing.
"""
import pathlib,json,hashlib,collections
P=pathlib.Path
source=P('/mnt/sharedata/cargo-target/agent2-round54/after-fast')
dst=P('/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/owner-gates-baselines');dst.mkdir(exist_ok=True)
for cohort in ('relational364','temporal18','pad52','trim350','reflect20','regexp274'):
    p=source/cohort/'results.jsonl'
    rows=[json.loads(l) for l in p.open() if l.strip()]
    ids=[(r['file'],r['scenario']) for r in rows]
    if len(ids)!=len(set(ids)):raise RuntimeError('duplicate cohort IDs')
    q=dst/(cohort+'.json')
    data=json.dumps(rows,indent=2,ensure_ascii=True)
    if q.exists() and q.read_text()!=data:raise RuntimeError('already frozen cohort different')
    q.write_text(data)
    print(cohort,len(rows),dict(collections.Counter(r['status'] for r in rows)),hashlib.sha256(q.read_bytes()).hexdigest())
