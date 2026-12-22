#!/usr/bin/env python3
"""Resume the pinned official strict VM-only Test262 campaign, with controlled parallelism."""
import collections, concurrent.futures, hashlib, json, pathlib, sys, time
import strict_full_campaign as original

P=pathlib.Path
m=original.m
sha=m.trusted.digest
binary=P("/mnt/sharedata/worktrack/agent3-round56-20261129/pinned-real-metal-v2-vm-cli")
root=P("/root/extraction/dataset/test262")
out=P("/mnt/sharedata/cargo-target/agent3-round56-official-full-20261129")
workers=12
timeout=2.0

def main():
    m.controls()
    manifest=json.loads((out/"manifest.json").read_text())
    assert manifest["binary_sha256"]==sha(binary), "Binary changed"
    assert manifest["suite_sha256"]==m.trusted.manifest(root), "Test262 source changed"
    assert manifest["trusted_runner_sha256"]==sha(m.TRUSTED), "Trusted verifier changed"
    assert manifest["strict_verifier_sha256"]==sha(P(m.__file__)), "Tier verifier changed"
    assert manifest["runner_sha256"]==sha(P(original.__file__)), "Original runner changed"
    assert manifest["planned"]==104193
    tasks=[(r["file"],r["scenario"]) for line in (out/"scenarios.jsonl").open() if (r:=json.loads(line))]
    assert len(tasks)==manifest["planned"] and len(tasks)==len(set(tasks)), "Invalid scenario ledger"
    prior=[]
    with (out/"results.jsonl").open() as f:
        for i,line in enumerate(f):
            row=json.loads(line)
            if (row["file"],row["scenario"])!=tasks[i]:
                raise RuntimeError("Result ID mismatch at index "+str(i))
            prior.append(row)
    counts=collections.Counter(r["status"] for r in prior)
    reasons=collections.Counter(r["reason"] for r in prior)
    cats=collections.Counter(r["classification"] for r in prior)
    start=time.monotonic()
    (out/"parallel-resume-manifest.json").write_text(json.dumps({
      "parallel_runner_sha256":sha(P(__file__)),"binary_sha256":sha(binary),
      "base_runner_sha256":manifest["runner_sha256"],"reused_result_rows":len(prior),
      "workers":workers,"timeout_seconds":timeout,"memory_limit":"systemd MemoryMax=8GiB, MemorySwapMax=0",
      "started_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())},indent=2))
    def checkpoint(complete):
        info={"complete":complete,"discovered_scenarios":manifest["discovered_scenarios"],
          "planned":len(tasks),"completed":sum(counts.values()),"counts":dict(counts),
          "reasons":dict(reasons),"classifications":dict(cats),
          "binary_sha256":manifest["binary_sha256"],"elapsed_seconds_parallel":round(time.monotonic()-start,2),
          "resumed_from":len(prior),"workers":workers}
        (out/"summary.tmp").write_text(json.dumps(info,indent=2))
        (out/"summary.tmp").replace(out/"summary.json")
    def one(task):
        try:row=m.trusted.assess(task,root,binary,timeout,out/"work")
        except BaseException as exc:
            row={"file":task[0],"scenario":task[1],
              "source_sha256":sha(root/task[0]),"status":"unverified",
              "reason":"runner_exception","runner_exception":str(exc)}
        row["raw_status"]=row["status"];row["raw_reason"]=row["reason"]
        row["status"],row["reason"]=m.certify(row)
        row["classification"]=original.classify(row)
        return row
    checkpoint(False)
    print("RESUMED",len(prior),"OF",len(tasks),"WITH",workers,"WORKERS",flush=True)
    with (out/"results.jsonl").open("a",buffering=1) as fp, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(len(prior),len(tasks),128):
            for row in pool.map(one,tasks[i:i+128]):
                fp.write(json.dumps(row,ensure_ascii=True)+"\n")
                counts[row["status"]]+=1;reasons[row["reason"]]+=1;cats[row["classification"]]+=1
            checkpoint(False)
            if (i-len(prior))//128%8==0:
                print("PROGRESS",sum(counts.values()),len(tasks),dict(counts),flush=True)
    assert sha(binary)==manifest["binary_sha256"] and m.trusted.manifest(root)==manifest["suite_sha256"]
    checkpoint(True)
    print("COMPLETE",dict(counts),flush=True)

if __name__=="__main__":main()
