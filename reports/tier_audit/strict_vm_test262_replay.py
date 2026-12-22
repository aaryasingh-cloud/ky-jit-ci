#!/usr/bin/env python3
"""Replay a pinned Test262 scenario ledger with explicit VM tier evidence.
The original trusted verifier remains unchanged. Parse negatives are frontend
results, not evidence of VM execution. No reference fallback can earn credit.
"""
import argparse, collections, concurrent.futures, hashlib, importlib.util
import json, pathlib, re, shutil, sys

P = pathlib.Path
TRUSTED = P(__file__).resolve().parents[1] / "t262_verify/trusted_verify.py"
spec = importlib.util.spec_from_file_location("trusted_verify", TRUSTED)
trusted = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trusted)
ORIGINAL_RUN = trusted.run

def trace(stderr):
    return {
        "entered": re.findall(r"^JX-TIER-ENTER: (\w+)\s*$", stderr, re.M),
        "completed": re.findall(r"^JX-TIER: (\w+)\s*$", stderr, re.M),
        "backend": re.findall(r"^JX-BACKEND: ([^\r\n]+)$", stderr, re.M),
    }

def vm_run(binary, args, timeout, work):
    result = ORIGINAL_RUN(binary, ["--tier=vm-only", *args], timeout, work)
    result["tier_evidence"] = trace(result["stderr"])
    return result

def certify(row):
    # Wrong-tier evidence invalidates any result, not just apparent passes.
    for phase in ("parse", "execution", "witness"):
        if phase not in row:
            continue
        t = row[phase].get("tier_evidence", {})
        enters, done, backend = (t.get(k, []) for k in ("entered", "completed", "backend"))
        if backend or any(x != "vm" for x in enters + done) or len(enters)>1 or len(done)>1:
            return "fail", "wrong_tier_or_replayed_execution"
        if phase == "parse" and (enters or done):
            return "fail", "parse_only_executed_guest"
    if row["status"] != "pass":
        return row["status"], row["reason"]
    if row.get("negative", {}).get("phase") in ("parse", "early"):
        return "pass", "frontend_parse_negative"
    negative = row.get("negative", {}).get("phase") == "runtime"
    for phase in ("execution", "witness"):
        t = row.get(phase, {}).get("tier_evidence", {})
        if t.get("entered") != ["vm"] or t.get("completed") != ([] if negative else ["vm"]):
            return "unverified", "missing_vm_execution_evidence"
    return "pass", "verified_vm_execution"

def controls():
    def row(t, negative=None):
        e = {"tier_evidence": trace(t)}
        return {"status":"pass", "reason":"test", "negative":negative or {}, "execution":e, "witness":e}
    v = "JX-TIER-ENTER: vm\nJX-TIER: vm\n"
    assert certify(row(v)) == ("pass","verified_vm_execution")
    assert certify(row(v.replace("vm","interpreter")))[0] == "fail"
    assert certify(row(v+v))[0] == "fail"
    assert certify(row(v+"JX-BACKEND: llvm21-metal\n"))[0] == "fail"
    assert certify(row(""))[0] == "unverified"
    assert certify(row("JX-TIER-ENTER: vm\n", {"phase":"runtime"}))[0] == "pass"
    assert certify(row(v, {"phase":"runtime"}))[0] == "unverified"
    assert certify({"status":"pass","reason":"test","negative":{"phase":"parse"},"parse":{"tier_evidence":trace("")}}) == ("pass","frontend_parse_negative")
    print("8 tier evidence controls passed", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=P)
    ap.add_argument("--root", type=P)
    ap.add_argument("--baseline", type=P)
    ap.add_argument("--out", type=P)
    ap.add_argument("--workers", type=int, default=1, choices=(1,2))
    ap.add_argument("--timeout", type=float, default=1)
    ap.add_argument("--controls-only", action="store_true")
    a = ap.parse_args()
    controls()
    if a.controls_only: return
    if not all((a.binary,a.root,a.baseline,a.out)): ap.error("binary, root, baseline and out required")
    root=a.root.resolve()
    old=json.loads(a.baseline.read_text())
    ids=[(r["file"],r["scenario"]) for r in old]
    if len(ids)!=len(set(ids)): raise ValueError("duplicate baseline scenarios")
    # Require the exact original files and harness bytes used for comparison.
    def input_manifest():
        paths={root/r["file"] for r in old}
        paths.update(p for p in (root/"harness").rglob("*") if p.is_file())
        return {str(p.relative_to(root)):trusted.digest(p) for p in sorted(paths)}
    inputs=input_manifest()
    for r in old:
        if inputs[r["file"]]!=r["source_sha256"]: raise ValueError("changed baseline source: "+r["file"])
    a.out.mkdir(parents=True,exist_ok=False)
    binary=a.out/"jx-frozen"
    shutil.copy2(a.binary,binary)
    bh=trusted.digest(binary)
    work=a.out/"work"; work.mkdir()
    manifest={"binary_sha256":bh,"source_binary":str(a.binary.resolve()),
              "baseline_sha256":trusted.digest(a.baseline),"runner_sha256":trusted.digest(P(__file__)),
              "trusted_runner_sha256":trusted.digest(TRUSTED),"inputs":inputs,"scenario_count":len(old),
              "timeout":a.timeout,"workers":a.workers}
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    trusted.run=vm_run
    def one(r):
        z=trusted.assess((r["file"],r["scenario"]),root,binary,a.timeout,work)
        for k in ("source_sha256","compiled_sha256","header_sha256"):
            if k in r and z.get(k)!=r[k]:
                z["status"]="unverified";z["reason"]="baseline_input_mismatch:"+k
        z["trusted_status"],z["trusted_reason"]=z["status"],z["reason"]
        z["status"],z["reason"]=certify(z)
        z["old_status"]=r["status"];z["old_reason"]=r["reason"]
        return z
    counts=collections.Counter(); transitions=collections.Counter(); reasons=collections.Counter()
    with (a.out/"results.jsonl").open("x",buffering=1) as ledger, concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for z in pool.map(one,old):
            ledger.write(json.dumps(z,ensure_ascii=True)+"\n")
            counts[z["status"]]+=1;transitions[z["old_status"]+" -> "+z["status"]]+=1;reasons[z["reason"]]+=1
    if trusted.digest(binary)!=bh or input_manifest()!=inputs: raise RuntimeError("input immutability failed")
    summary={"counts":dict(counts),"transitions":dict(transitions),"reasons":dict(reasons),"scenarios":len(old),"binary_sha256":bh,"complete":True}
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
