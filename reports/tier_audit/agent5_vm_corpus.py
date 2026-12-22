#!/usr/bin/env python3
"""Full-corpus scenario manifest and strict VM execution audit.
Reuses trusted assessment and strict replay certification; never upgrades a verdict.
A sample is not a full-corpus compatibility estimate.
"""
import argparse, collections, concurrent.futures, hashlib, json, pathlib, shutil
import strict_vm_test262_replay as replay
T = replay.trusted
P = pathlib.Path

def discover(root):
    tasks = []
    inputs = {}
    for subtree in ("test", "harness"):
        for p in sorted((root/subtree).rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            inputs[rel] = T.digest(p)
            if subtree != "test" or p.suffix != ".js" or "_FIXTURE" in rel or p.name.startswith("."):
                continue
            try:
                m = T.metadata(p.read_bytes())
                flags = set((m or {}).get("flags", []))
                invalid = m is None or {"onlyStrict", "noStrict"} <= flags
            except Exception:
                flags, invalid = set(), True
            if invalid:
                scenarios = ["metadata unknown"]
            elif "module" in flags or "onlyStrict" in flags:
                scenarios = ["strict mode"]
            elif "raw" in flags or "noStrict" in flags:
                scenarios = ["default"]
            else:
                scenarios = ["default", "strict mode"]
            for s in scenarios:
                tasks.append((rel, s))
    assert len(tasks) == len(set(tasks))
    return tasks, inputs

def classify(row):
    status, reason = replay.certify(row)
    if status == "pass" and reason == "frontend_parse_negative":
        if not row.get("parse"):
            return "unverified", "missing_parse_evidence"
        return "frontend_pass", reason
    if status == "pass" and reason == "verified_vm_execution":
        return "vm_pass", reason
    return status, reason

def one(task, root, binary, timeout, work, inputs):
    f, s = task
    if s == "metadata unknown":
        return dict(file=f, scenario=s, status="unverified", reason="invalid_or_missing_metadata")
    z = T.assess(task, root, binary, timeout, work)
    z["trusted_status"], z["trusted_reason"] = z["status"], z["reason"]
    z["status"], z["reason"] = classify(z)
    if z.get("source_sha256") != inputs[f]:
        z["status"], z["reason"] = "unverified", "source_changed"
    return z

def dump(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2)
        stream.write("\n")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=P, required=True)
    p.add_argument("--binary", type=P, required=True)
    p.add_argument("--out", type=P, required=True)
    p.add_argument("--workers", type=int, choices=(1,2), default=2)
    p.add_argument("--timeout", type=float, default=5)
    p.add_argument("--sample", type=int, default=0, help="deterministic hash-ordered sample; zero means all")
    a = p.parse_args()
    if a.sample < 0 or a.timeout <= 0: p.error("invalid sample or timeout")
    replay.controls()
    root, out = a.root.resolve(), a.out.resolve()
    tasks, inputs = discover(root)
    out.mkdir(parents=True, exist_ok=False)
    binary = out/"jx-frozen"
    shutil.copy2(a.binary, binary)
    bh = T.digest(binary)
    work = out/"work"; work.mkdir()
    chosen = sorted(tasks, key=lambda t: hashlib.sha256(("\0".join(t)).encode()).digest())[:a.sample] if a.sample else tasks
    with (out/"scenarios.jsonl").open("x") as f:
        for file, scenario in tasks:
            f.write(json.dumps(dict(file=file,scenario=scenario))+"\n")
    dump(out/"inputs.json",inputs)
    dump(out/"manifest.json",dict(binary_sha256=bh, corpus_scenarios=len(tasks),
        selected_scenarios=len(chosen), sample=bool(a.sample), timeout=a.timeout,
        workers=a.workers, inputs_sha256=T.digest(out/"inputs.json"),
        scenario_sha256=T.digest(out/"scenarios.jsonl"),
        runner_sha256=T.digest(P(__file__)), replay_sha256=T.digest(P(replay.__file__)),
        trusted_sha256=T.digest(P(T.__file__))))
    T.run = replay.vm_run
    counts, clusters = collections.Counter(), collections.Counter()
    seen = set()
    print("DISCOVERED",len(tasks),"SELECTED",len(chosen),flush=True)
    with (out/"results.jsonl").open("x",buffering=1) as ledger, concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for offset in range(0,len(chosen),64):
            for z in pool.map(lambda t: one(t,root,binary,a.timeout,work,inputs),chosen[offset:offset+64]):
                ident=(z["file"],z["scenario"])
                if ident in seen: raise RuntimeError("duplicate scenario")
                seen.add(ident)
                counts[z["status"]]+=1
                if z["status"] not in ("vm_pass","frontend_pass"):
                    clusters[(z["file"].split("/")[1],z["reason"])]+=1
                ledger.write(json.dumps(z,ensure_ascii=True)+"\n")
            print("CHECKPOINT",len(seen),dict(counts),flush=True)
    if seen != set(chosen) or T.digest(binary)!=bh or discover(root)!=(tasks,inputs):
        raise RuntimeError("audit inputs changed or ledger incomplete")
    dump(out/"summary.json",dict(complete=True,full_corpus=not bool(a.sample),
         corpus_scenarios=len(tasks),selected=len(chosen),counts=dict(counts),
         failure_clusters=[dict(family=k[0],reason=k[1],count=v) for k,v in clusters.most_common()],
         binary_sha256=bh,ledger_sha256=T.digest(out/"results.jsonl")))
    print("COMPLETE",dict(counts),flush=True)

if __name__ == "__main__":
    main()
