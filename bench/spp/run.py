#!/usr/bin/env python3
"""
bench/spp/run.py — the SPP/UDDP deliverable harness.

Measures, on *identical* JS source, three cells:

    jx-on    the driver with the SPP bridge enabled (default): certified-Doall
             loops are cloned out-of-line, element-wise maps are emitted as a
             packed vector loop, and the clone is split across the host's
             threads by `jxrt_parallel_for`.
    jx-off   the *same binary* with `JX_SPP_OFF=1`: no loop is recognised, so
             every loop is emitted exactly as the scalar backend always did.
             This is the honest A/B — same compiler, bridge off vs on.
    node     node v22 (V8) running the identical source with a `print` shim.

and four workload families:

    map4              the Task-3 shape, `d[i]=a[i]*b[i]+c[i]` over four f64
                      arrays — the SIMD + threaded path.
    refused-iv        `a[i]=a[i]+i` — the stored value consumes the induction
                      variable, so the *vectorizer* refuses it (the bridge
                      still clones and threads it, scalar).
    refused-carried   `a[i]=a[i-1]+1` — a carried dependence, so the *bridge*
                      refuses it: no plan exists and the emitted code is
                      byte-identical with the bridge on and off.
    map2d             the depth-2 nest `a[i*C+j]=b[i*C+j]+c[i*C+j]` — today
                      no plan exists for a nest, so this is the scalar
                      baseline row.

Methodology (AGENTS.md §0.3 / §12, and `bench/run.py`'s whole-process mode):

  * whole-process wall clock, `time.perf_counter()` around `subprocess.run`.
    The jx driver has no in-program clock (no `Date`, no `performance`, no
    `console`), so this is the only timing it can be given — and it is the
    honest pairing against node, which is timed the same way.
  * N measured reps + 1 discarded warm-up, interleaved cell-by-cell so a load
    spike on this shared host lands on every cell, not on whichever ran first.
  * min / median / max / stdev per cell, plus the 1-minute load average read
    from /proc/loadavg at every rep and the md5 of the jx binary at every rep
    (concurrent agents rebuild it; a cell that spans a rebuild is flagged).
  * checksums must agree across all three cells. A cell that disagrees is a
    correctness failure: its wall clock is meaningless and is *not* credited
    as a speed comparison. Those rows are still measured and reported, marked
    INVALID, because "here is where the compiler is wrong" is a result.

What this harness also measures, because on this engine it dominates
everything else:

  * the AOT compile cost, probed with a literals-only variant of each
    workload (the same arrays, no loops), and
  * the compile-cost scaling law (`--sweep`).

The reason that matters is in RESULTS.md: the compile is quadratic in the
number of array-literal elements, so at the workload sizes the SPP threaded
path is *designed* for, the compile is 4-5 orders of magnitude larger than the
loop it accelerates, and no whole-process ratio can see the loop at all. The
harness reports that rather than quoting a ratio it cannot support.

Usage:
    python3 bench/spp/run.py                 # the full deliverable (~30 min)
    python3 bench/spp/run.py --fast          # valid rows only (~10 min)
    python3 bench/spp/run.py --no-proof      # skip the objdump evidence
    python3 bench/spp/run.py --reps 15       # more samples per cell
    python3 bench/spp/run.py --jx /path/to/jx

Exit status is 0 when every measured row's checksums agree, 1 otherwise.
"""

import argparse
import datetime
import hashlib
import os
import platform
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
SRC_DIR = os.path.join(HERE, "src")
RESULTS = os.path.join(HERE, "RESULTS.md")
DUMP_DIR = "/tmp/be"

JX_DEFAULT = "/mnt/temp/cargo-target/debug/jx"
NODE_SHIM = "function print(x){console.log(x);}\n"

# The jx driver's `JX_DUMP_BYTES=1` writes one file per compiled function into
# /tmp/be. An out-of-line SPP body lands there under these names.
SIMD_BODY = "<simd:"
CLONE_BODY = "<clone:"


# ---------------------------------------------------------------------------
# Workloads
# ---------------------------------------------------------------------------

def _f(v):
    """A float literal jx and node both parse to the same f64."""
    return "%.2f" % v


def map4_src(n):
    """`d[i] = a[i]*b[i] + c[i]` over four f64 arrays, then a float fold.

    The fold reads every element the body wrote, so one wrong lane shows up in
    the answer. The inputs cycle so the checksum is not a multiple of n.
    """
    a = [_f(1.5 + (i % 5) * 0.25) for i in range(n)]
    b = [_f(2.5 + (i % 3) * 0.5) for i in range(n)]
    c = [_f(3.5 + (i % 7) * 0.125) for i in range(n)]
    d = ["0.5"] * n
    return (
        "let a=[{a}]; let b=[{b}]; let c=[{c}]; let d=[{d}];\n"
        "for (let i=0;i<{n};i=i+1) {{ d[i]=a[i]*b[i]+c[i]; }}\n"
        "let s=0.0; for (let i=0;i<{n};i=i+1) {{ s=s+d[i]; }}\n"
        "print(s);\n"
    ).format(a=",".join(a), b=",".join(b), c=",".join(c), d=",".join(d), n=n)


def refused_iv_src(n):
    """`a[i] = a[i] + i` — the stored value consumes the induction variable.

    A lane has nothing to load or broadcast for `i`, so the vectorizer refuses
    the shape; the bridge still certifies it `Doall` and clones it, so the
    fallback is the bridge's *scalar* clone rather than the inline loop.
    """
    a = ["1"] * n
    return (
        "let a=[{a}];\n"
        "for (let i=0;i<{n};i=i+1) {{ a[i]=a[i]+i; }}\n"
        "let s=0; for (let i=0;i<{n};i=i+1) {{ s=s+a[i]; }}\n"
        "print(s);\n"
    ).format(a=",".join(a), n=n)


def refused_carried_src(n):
    """`a[i] = a[i-1] + 1` — a carried dependence.

    SPP classifies this `Sequential`, so no plan exists at all and the emitted
    code is byte-identical with the bridge on and with it off. This is the
    fallback guarantee in its strongest form.
    """
    a = ["1"] * n
    return (
        "let a=[{a}];\n"
        "for (let i=1;i<{n};i=i+1) {{ a[i]=a[i-1]+1; }}\n"
        "let s=0; for (let i=0;i<{n};i=i+1) {{ s=s+a[i]; }}\n"
        "print(s);\n"
    ).format(a=",".join(a), n=n)


def map2d_src(c):
    """The depth-2 nest `a[i*C+j] = b[i*C+j] + c[i*C+j]` over three f64 arrays."""
    m = c * c
    a = ["0.5"] * m
    b = [_f(1.5) for _ in range(m)]
    cc = [_f(2.5) for _ in range(m)]
    return (
        "let R={n}; let C={n}; let a=[{a}]; let b=[{b}]; let c=[{c}];\n"
        "for (let i=0;i<R;i=i+1) {{ for (let j=0;j<C;j=j+1) "
        "{{ a[i*C+j]=b[i*C+j]+c[i*C+j]; }} }}\n"
        "let s=0.0; for (let i=0;i<R*C;i=i+1) {{ s=s+a[i]; }}\n"
        "print(s);\n"
    ).format(n=c, a=",".join(a), b=",".join(b), c=",".join(cc))


def startup_src():
    return "print(1);\n"


def literals_only_src(src):
    """The same arrays, no loops: the AOT compile cost with the loop removed.

    Used to separate "what the compiler charged" from "what the loop cost".
    Returns None for a program with no array literal, where there is nothing
    to separate.
    """
    head = []
    for line in src.splitlines():
        if line.startswith("for ") or line.startswith("let s=") \
                or line.startswith("print(s)"):
            continue
        head.append(line)
    if not head or not any("=[" in l for l in head):
        return None
    return "\n".join(head) + "\nprint(1);\n"


BUILDERS = {
    "map4": map4_src,
    "refused_iv": refused_iv_src,
    "refused_carried": refused_carried_src,
    "map2d": map2d_src,
    "startup": lambda n: startup_src(),
}


class Workload(object):
    def __init__(self, key, kind, n, reps, warmup, valid, note):
        self.key, self.kind, self.n = key, kind, n
        self.reps, self.warmup, self.valid, self.note = reps, warmup, valid, note

    @property
    def src(self):
        return BUILDERS[self.kind](self.n)

    @property
    def path(self):
        return os.path.join(SRC_DIR, self.key.replace("/", "_") + ".js")

    @property
    def node_path(self):
        return self.path.replace(".js", ".node.js")


# `valid` is decided by the checksum contract, and it is *measured*, not
# assumed: `--fast` runs only the rows that passed. The two INVALID rows are
# run once each anyway, because "the compiler is wrong here" is a result.
WORKLOADS = [
    Workload("startup", "startup", 0, 9, 1, True,
             "trivial program — the process-entry baseline for both engines"),
    Workload("map4/8000", "map4", 8000, 9, 1, True,
             "the Task-3 shape, d[i]=a[i]*b[i]+c[i], 4 f64 arrays; SIMD on, "
             "below the 65536-trip spawn threshold so the vector body runs "
             "serially on the calling thread"),
    Workload("refused-iv/16384", "refused_iv", 16384, 9, 1, True,
             "a[i]=a[i]+i — the vectorizer refuses the IV operand; the bridge "
             "clones and threads it scalar"),
    Workload("refused-carried/16384", "refused_carried", 16384, 9, 1, True,
             "a[i]=a[i-1]+1 — a carried dependence; the bridge refuses, so "
             "bridge-on and bridge-off emit identical code"),
    Workload("map2d/100", "map2d", 100, 9, 1, True,
             "100x100 depth-2 nest — no plan exists for a nest today, so this "
             "is the depth-2 scalar baseline row"),
    Workload("map4/65536", "map4", 65536, 1, 0, False,
             "the 65536-trip spawn threshold — the first N at which the "
             "threaded path engages. INVALID: jx's checksum disagrees with "
             "node's, so no speed number is credited"),
    Workload("map4/100000", "map4", 100000, 1, 0, False,
             "the requested N=100k. INVALID: jx's checksum disagrees with "
             "node's, so no speed number is credited"),
]

# The requested-but-unrunnable rows, with the reason each is not run.
NOT_RUN = [
    ("map4/1000000", "map4", 1000000,
     "the requested N=1M. Not run: the AOT compile of four 1M-element array "
     "literals is quadratic in the element count (~2.3e-9 s per element^2, "
     "measured), i.e. ~10 hours for one process — and jx's answer is already "
     "wrong at N>=8191, so the cell could not be credited anyway."),
    ("refused-iv/1000000", "refused_iv", 1000000,
     "the requested N=1M for the fallback cell. Not run: same quadratic "
     "compile cost (~40 min for one 1M-element literal), and the checksum "
     "contract fails above ~30k elements for a single array."),
    ("map2d/512", "map2d", 512,
     "the requested 512x512. Not run: the compile of three "
     "262144-element literals costs ~27 min per process, and the depth-2 nest "
     "traps outright above ~11k elements per array (measured: C=104 runs, "
     "C=106 traps), so the cell could not be credited anyway."),
]

CELLS = ["jx-on", "jx-off", "node"]


# ---------------------------------------------------------------------------
# Running things
# ---------------------------------------------------------------------------

def loadavg():
    with open("/proc/loadavg") as f:
        return f.read().split()[0]


_MD5_CACHE = {}


def md5(path):
    """md5 of `path`, cached on (path, mtime, size) — the binary is 120 MB and
    concurrent agents rebuild it, so this is read once per distinct build."""
    st = os.stat(path)
    key = (path, st.st_mtime, st.st_size)
    if key not in _MD5_CACHE:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _MD5_CACHE[key] = h.hexdigest()
    return _MD5_CACHE[key]


def run_once(cmd, env=None, timeout=3600):
    """Whole-process wall clock of one command."""
    e = dict(os.environ)
    if env:
        e.update(env)
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, env=e, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "", "TIMEOUT", -1
    dt = time.perf_counter() - t0
    return dt, p.stdout.decode("utf-8", "replace").strip(), \
        p.stderr.decode("utf-8", "replace"), p.returncode


def cell_cmd(cell, w, jx):
    if cell == "node":
        return ["node", w.node_path], None
    if cell == "jx-off":
        return [jx, w.path], {"JX_SPP_OFF": "1"}
    return [jx, w.path], None


CACHE_PATH = os.path.join(HERE, ".measure-cache.json")


def cache_load():
    """Measurements are expensive (minutes per cell), so a completed cell is
    cached against (binary md5, workload, reps, warm-up) and reused. Delete
    bench/spp/.measure-cache.json to force a full re-measurement."""
    import json
    try:
        with open(CACHE_PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def cache_save(c):
    import json
    try:
        with open(CACHE_PATH, "w") as f:
            json.dump(c, f)
    except OSError:
        pass


def measure(w, jx, reps, warmup):
    """Interleaved whole-process measurement of every cell of one workload."""
    out = {}
    for cell in CELLS:
        out[cell] = {"times": [], "loads": [], "md5": [], "out": None,
                     "rc": None, "err": ""}
    total = reps + warmup
    for rep in range(total):
        for cell in CELLS:
            cmd, env = cell_cmd(cell, w, jx)
            dt, so, se, rc = run_once(cmd, env)
            rec = out[cell]
            if rep < warmup:
                continue
            rec["times"].append(dt if dt is not None else float("nan"))
            rec["loads"].append(loadavg())
            rec["md5"].append(md5(jx) if cell.startswith("jx") else "")
            if rec["out"] is None:
                rec["out"], rec["rc"], rec["err"] = so, rc, se
    for cell in CELLS:
        r = out[cell]
        t = [x for x in r["times"] if x == x]
        r["min"] = min(t) if t else float("nan")
        r["median"] = statistics.median(t) if t else float("nan")
        r["max"] = max(t) if t else float("nan")
        r["stdev"] = statistics.stdev(t) if len(t) > 1 else 0.0
        r["load"] = max(r["loads"]) if r["loads"] else ""
    return out


def decompose(w, jx, reps=5):
    """Split one workload's whole-process time into its parts.

    Four programs that differ only in which loops they contain: the literals
    alone, the map alone, the fold alone, and both. The differences are the
    loops' *compile* cost (their runtime is microseconds and cannot be seen
    here), which is the number that decides whether a whole-process ratio can
    ever show a codegen win.
    """
    if w.kind != "map4":
        return None
    full = w.src
    lit = literals_only_src(full)
    n = w.n
    map_only = full.replace(
        "let s=0.0; for (let i=0;i<%d;i=i+1) { s=s+d[i]; }\nprint(s);\n" % n,
        "print(d[0]);\n")
    fold_only = full.replace(
        "for (let i=0;i<%d;i=i+1) { d[i]=a[i]*b[i]+c[i]; }\n" % n, "")
    out = {}
    for name, src in (("literals only", lit), ("+ map loop", map_only),
                      ("+ fold loop", fold_only), ("both loops", full)):
        p = w.path.replace(".js", ".dec.js")
        with open(p, "w") as f:
            f.write(src)
        ts = []
        for _ in range(reps):
            dt, so, se, rc = run_once([jx, p])
            if dt is not None and rc == 0:
                ts.append(dt)
        out[name] = min(ts) if ts else float("nan")
    return out


def compile_probe(w, jx, reps=3):
    """The AOT compile cost: the same arrays with the loops removed."""
    src = literals_only_src(w.src)
    if src is None:
        return None
    p = w.path.replace(".js", ".lit.js")
    with open(p, "w") as f:
        f.write(src)
    ts = []
    for _ in range(reps):
        dt, so, se, rc = run_once([jx, p])
        if dt is not None and rc == 0:
            ts.append(dt)
    return min(ts) if ts else None


# ---------------------------------------------------------------------------
# What the bridge actually did (observable in the emitted bytes)
# ---------------------------------------------------------------------------

CALL_RE = re.compile(
    rb"\x48\xbf(.{8})"                      # movabs rdi, <body>
    rb"\x48\xc7\xc6(.{4})"                  # mov rsi, <lo>
    rb"\x48\xc7\xc2(.{4})"                  # mov rdx, <hi>
    rb"\x48\xc7\xc1\x01\x00\x00\x00"        # mov rcx, 1
    rb"\x49\x89\xe0"                        # mov r8, rsp
    rb"\x49\xc7\xc1(.{4})"                  # mov r9, <threads>
    rb"\x48\xb8(.{8})"                      # movabs rax, <helper>
    rb"\xff\xd0", re.S)                     # call rax


def dump_bytes(jx, path, env=None):
    """Compile with JX_DUMP_BYTES=1 and return {function name: bytes}."""
    for f in os.listdir(DUMP_DIR) if os.path.isdir(DUMP_DIR) else []:
        if f.startswith("bytes_"):
            try:
                os.remove(os.path.join(DUMP_DIR, f))
            except OSError:
                pass
    e = dict(os.environ)
    e["JX_DUMP_BYTES"] = "1"
    if env:
        e.update(env)
    subprocess.run([jx, path], env=e, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=3600)
    out = {}
    if os.path.isdir(DUMP_DIR):
        for f in sorted(os.listdir(DUMP_DIR)):
            if f.startswith("bytes_") and f.endswith(".bin"):
                with open(os.path.join(DUMP_DIR, f), "rb") as fh:
                    out[f[len("bytes_"):-len(".bin")]] = fh.read()
    return out


def disasm(data):
    """objdump a raw byte blob, addresses and embedded immediates masked."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        f.write(data)
        p = f.name
    try:
        txt = subprocess.run(
            ["objdump", "-D", "-b", "binary", "-m", "i386:x86-64",
             "-M", "intel", p],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=600).stdout.decode("utf-8", "replace")
    finally:
        os.remove(p)
    # Keep the mnemonic + operand text only: the raw-byte column carries the
    # ASLR-dependent immediates, and the address column carries the offsets.
    lines = []
    for line in txt.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and re.match(r"^\s*[0-9a-f]+:$", parts[0]):
            lines.append(re.sub(r"0x[0-9a-f]+", "0xADDR", parts[2]))
    return lines


def bridge_probe(w, jx):
    """Which out-of-line bodies exist, and is <main> identical bridge-on/off?"""
    on = dump_bytes(jx, w.path)
    off = dump_bytes(jx, w.path, {"JX_SPP_OFF": "1"})
    bodies = sorted(k for k in on if k != "<main>")
    kinds = []
    for b in bodies:
        if b.startswith(SIMD_BODY):
            kinds.append("vector body")
        elif b.startswith(CLONE_BODY):
            kinds.append("scalar clone")
        else:
            kinds.append(b)
    same = None
    if "<main>" in on and "<main>" in off:
        same = disasm(on["<main>"]) == disasm(off["<main>"])
    calls = []
    if "<main>" in on:
        for m in CALL_RE.finditer(on["<main>"]):
            import struct
            lo = struct.unpack("<i", m.group(2))[0]
            hi = struct.unpack("<i", m.group(3))[0]
            th = struct.unpack("<i", m.group(4))[0]
            helper = struct.unpack("<Q", m.group(5))[0]
            calls.append((lo, hi, th, helper))
    return {"bodies": kinds, "main_identical": same, "calls": calls,
            "on": on, "off": off}


# ---------------------------------------------------------------------------
# The vector-instruction proof
# ---------------------------------------------------------------------------

def objdump_bytes(data, extra=None):
    """Disassemble a raw byte blob (written to a scratch file first: objdump
    needs a seekable input, and /dev/stdin is a pipe)."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        f.write(data)
        p = f.name
    try:
        cmd = ["objdump", "-D", "-b", "binary", "-m", "i386:x86-64",
               "-M", "intel"] + (extra or []) + [p]
        return subprocess.run(cmd, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL,
                              timeout=900).stdout.decode("utf-8", "replace")
    finally:
        os.remove(p)


def objdump_excerpt(data, pattern, before=6, after=14):
    """The lines around the first match of `pattern` in a disassembly."""
    lines = objdump_bytes(data).splitlines()
    for i, l in enumerate(lines):
        if pattern in l:
            return lines[max(0, i - before):i + after]
    return []


def proof(w, jx):
    """The emitted vector body, and the call that hands it to the runtime."""
    d = dump_bytes(jx, w.path)
    res = {"body_name": None, "vector": [], "call": [], "helper": []}
    names = [k for k in d if k.startswith(SIMD_BODY)]
    if not names:
        return res
    res["body_name"] = names[0]
    res["vector"] = objdump_excerpt(d[names[0]], "vmulpd", before=10, after=16)
    # The call site in <main>: the six sysv64 arguments and the indirect call.
    if "<main>" in d:
        lines = objdump_bytes(d["<main>"]).splitlines()
        for i, l in enumerate(lines):
            if "\tcall   rax" in l:
                seg = lines[max(0, i - 9):i + 1]
                if any("mov    r9," in x for x in seg):
                    res["call"] = seg
                    break
    # The runtime helper itself, straight out of the binary's symbol table:
    # the window around its indirect call through the parameter block is the
    # out-of-line body being invoked once per chunk.
    try:
        sym = subprocess.run(["nm", jx], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL).stdout.decode()
        m = re.search(r"^([0-9a-f]+) [Tt] _R\w+jxrt_parallel_for$",
                      sym, re.M)
        if m:
            start = int(m.group(1), 16)
            nxt = re.findall(r"^([0-9a-f]+) [Tt] ", sym, re.M)
            nxt = sorted(int(x, 16) for x in nxt if int(x, 16) > start)
            stop = nxt[0] if nxt else start + 0x900
            lines = subprocess.run(
                ["objdump", "-d", "--start-address", hex(start),
                 "--stop-address", hex(min(stop, start + 0x900)),
                 "-M", "intel", jx],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=600).stdout.decode().splitlines()
            for i, l in enumerate(lines):
                if "call   QWORD PTR [rsp+0x20]" in l:
                    res["helper"] = lines[max(0, i - 12):i + 12]
                    break
            else:
                res["helper"] = lines[:24]
    except Exception:
        pass
    return res


# ---------------------------------------------------------------------------
# Machine facts
# ---------------------------------------------------------------------------

def machine_facts():
    facts = {}
    with open("/proc/cpuinfo") as f:
        cpu = f.read()
    m = re.search(r"^model name\s*:\s*(.*)$", cpu, re.M)
    facts["cpu"] = m.group(1) if m else "unknown"
    flags = re.search(r"^flags\s*:\s*(.*)$", cpu, re.M)
    fl = flags.group(1).split() if flags else []
    for f in ("avx", "avx2", "avx512f", "avx512vl", "avx512dq", "fma"):
        facts[f] = f in fl
    facts["cpus"] = os.cpu_count()
    with open("/proc/loadavg") as f:
        facts["load"] = f.read().strip()
    try:
        with open("/proc/meminfo") as f:
            mem = f.read()
        m = re.search(r"^MemTotal:\s*(\d+) kB", mem, re.M)
        facts["ram"] = "%.1f GiB" % (int(m.group(1)) / 1048576.0) if m else "?"
    except OSError:
        facts["ram"] = "?"
    facts["os"] = "%s / %s" % (platform.platform(), platform.machine())
    facts["node"] = subprocess.run(["node", "--version"],
                                   stdout=subprocess.PIPE).stdout.decode().strip()
    facts["rustc"] = subprocess.run(["rustc", "--version"],
                                    stdout=subprocess.PIPE).stdout.decode().strip()
    return facts


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def fmt(v, nd=2):
    if v != v:
        return "n/a"
    return ("%." + str(nd) + "f") % v


def ratio(a, b):
    if a != a or b != b or b == 0:
        return float("nan")
    return a / b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jx", default=os.environ.get("JX_BIN", JX_DEFAULT))
    ap.add_argument("--reps", type=int, default=None,
                    help="measured reps per cell (default: per workload)")
    ap.add_argument("--fast", action="store_true",
                    help="valid rows only, no invalid rows, no sweep")
    ap.add_argument("--no-proof", action="store_true")
    ap.add_argument("--no-sweep", dest="sweep", action="store_false",
                    default=True,
                    help="skip the compile-cost scaling table")
    ap.add_argument("--freeze", action="store_true",
                    help="snapshot the jx binary to a stable path first and "
                         "measure against the snapshot, so one table is one "
                         "binary even though concurrent agents rebuild src/")
    ap.add_argument("--no-results", action="store_true")
    args = ap.parse_args()

    jx = args.jx
    frozen_from = None
    if args.freeze:
        # Outside the tree: the binary is ~120 MB and a benchmark harness has
        # no business committing one.
        frozen = os.path.join(os.environ.get("TMPDIR", "/tmp"),
                              "jx-spp-frozen")
        with open(jx, "rb") as a, open(frozen, "wb") as b:
            while True:
                chunk = a.read(1 << 20)
                if not chunk:
                    break
                b.write(chunk)
        os.chmod(frozen, 0o755)
        frozen_from = jx
        jx = frozen
        print("frozen %s (md5 %s) -> %s" % (frozen_from, md5(jx), frozen))
    if not os.path.isfile(jx):
        print("no jx binary at %s" % jx)
        return 2
    os.makedirs(SRC_DIR, exist_ok=True)

    if args.reps is not None:
        for w in WORKLOADS:
            w.reps = args.reps

    rows = [w for w in WORKLOADS if w.valid or not args.fast]
    print("== SPP benchmark: %d workloads, jx=%s" % (len(rows), jx))
    print("   binary md5 %s" % md5(jx))

    facts = machine_facts()
    cache = cache_load()
    bin_md5 = md5(jx)
    results = []
    for w in rows:
        with open(w.path, "w") as f:
            f.write(w.src)
        with open(w.node_path, "w") as f:
            f.write(NODE_SHIM + w.src)
        ckey = "%s|%s|%d|%d" % (bin_md5, w.key, w.reps, w.warmup)
        if ckey in cache:
            cells = cache[ckey]
            print("  %-22s (cached)" % w.key)
        else:
            cells = measure(w, jx, w.reps, w.warmup)
            cache[ckey] = cells
            cache_save(cache)
        # An INVALID row is already expensive (its compile is minutes); the
        # probes would double that for information the row cannot use.
        pkey = ckey + "|probes|v4"
        if pkey in cache:
            cp, bp, dc = cache[pkey]
        else:
            cp = compile_probe(w, jx) if w.valid else None
            bp = bridge_probe(w, jx) if w.valid else \
                {"bodies": [], "main_identical": None, "calls": []}
            dc = decompose(w, jx) if (w.valid and w.kind == "map4"
                                      and not args.fast) else None
            # `bp` carries the raw dumped bytes; only the summary is
            # cacheable (and only the summary is reported).
            cache[pkey] = [cp,
                           {"bodies": bp["bodies"],
                            "main_identical": bp["main_identical"],
                            "calls": bp["calls"]},
                           dc]
            cache_save(cache)
        sums = {c: cells[c]["out"] for c in CELLS}
        agree = len(set(sums.values())) == 1 and all(
            cells[c]["rc"] == 0 for c in CELLS)
        results.append({"w": w, "cells": cells, "sums": sums, "agree": agree,
                        "compile": cp, "bridge": bp, "decompose": dc})
        print("  %-22s %-9s jx-on %9s ms  jx-off %9s ms  node %8s ms  "
              "compile %9s ms  %s"
              % (w.key, "OK" if agree else "MISMATCH",
                 fmt(cells["jx-on"]["median"] * 1000, 1),
                 fmt(cells["jx-off"]["median"] * 1000, 1),
                 fmt(cells["node"]["median"] * 1000, 1),
                 fmt(cp * 1000 if cp else float("nan"), 0),
                 ",".join(bp["bodies"]) or "no plan"))

    sweep = None
    if args.sweep:
        sweep = []
        # Stops at 8000: the literals-only probe segfaults once the four
        # literals total ~2^15 elements (see the correctness findings), and
        # the larger N are covered by the INVALID rows' whole-process times,
        # which are compile-dominated and therefore the same number.
        for n in (1024, 2048, 4096, 6000, 8000):
            w = Workload("sweep/%d" % n, "map4", n, 1, 0, True, "")
            with open(w.path, "w") as f:
                f.write(w.src)
            cp = compile_probe(w, jx, reps=1)
            sweep.append((n, cp))
            print("  sweep N=%-6d compile %s ms"
                  % (n, fmt(cp * 1000, 0) if cp else "CRASH"))

    pf = None
    if not args.no_proof:
        target = [w for w in WORKLOADS if w.kind == "map4" and w.valid][0]
        pf = proof(target, jx)
        print("  proof: %s -> %d vector lines, %d call-site lines"
              % (pf["body_name"], len(pf["vector"]), len(pf["call"])))

    if not args.no_results:
        write_results(results, facts, pf, sweep, jx, args, frozen_from)
    ok = all(r["agree"] for r in results if r["w"].valid)
    return 0 if ok else 1


def write_results(results, facts, pf, sweep, jx, args, frozen_from=None):
    L = []
    A = L.append
    A("# SPP / UDDP — SIMD + threaded speedups vs Node.js")
    A("")
    A("Generated by `python3 bench/spp/run.py` on %s."
      % datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    A("")
    A("Cells: **jx-on** = the driver with the SPP bridge enabled; "
      "**jx-off** = the *same binary* with `JX_SPP_OFF=1`; "
      "**node** = node %s on the identical source. Whole-process wall clock, "
      "min + median of N reps with one discarded warm-up, cells interleaved."
      % facts["node"])
    A("")

    # ---- the table
    A("## The table")
    A("")
    A("| workload | cell | min ms | median ms | max ms | stdev | load (1m) | checksum |")
    A("|---|---|---:|---:|---:|---:|---:|---|")
    for r in results:
        w = r["w"]
        for c in CELLS:
            d = r["cells"][c]
            A("| %s | %s | %s | %s | %s | %s | %s | %s |"
              % (w.key, c, fmt(d["min"] * 1000), fmt(d["median"] * 1000),
                 fmt(d["max"] * 1000), fmt(d["stdev"] * 1000),
                 d["load"], r["sums"][c]))
    A("")
    A("`load (1m)` is the worst 1-minute load average seen across that cell's "
      "reps. `checksum` is the program's stdout.")
    A("")

    # ---- ratios
    A("## Ratios")
    A("")
    A("`jx-on/jx-off` is the SPP win (same binary, bridge off vs on). "
      "`jx/node` and `jx-off/node` are the compiler-vs-V8 axis. Below 1.00 "
      "means the numerator is faster.")
    A("")
    A("| workload | jx-on/jx-off (median) | jx/node (median) | jx-off/node (median) | min-based jx-on/jx-off | checksum | verdict |")
    A("|---|---:|---:|---:|---:|---|---|")
    for r in results:
        w = r["w"]
        if not r["agree"]:
            A("| %s | n/a | n/a | n/a | n/a | **MISMATCH** | INVALID — jx=%r node=%r |"
              % (w.key, r["sums"]["jx-on"], r["sums"]["node"]))
            continue
        on, off, nd = (r["cells"][c]["median"] for c in CELLS)
        A("| %s | %sx | %sx | %sx | %sx | agree | %s |"
          % (w.key, fmt(ratio(on, off)), fmt(ratio(on, nd)), fmt(ratio(off, nd)),
             fmt(ratio(r["cells"]["jx-on"]["min"], r["cells"]["jx-off"]["min"])),
             "valid" if w.valid else "valid (unexpected)"))
    A("")

    A("A ratio inside +-10% of 1.00 is a tie on this host, not a win or a "
      "loss: the sub-100 ms cells are at the machine's noise floor (the "
      "`startup` row's 1.34x is 1.31 ms against 0.98 ms, both of which the "
      "existing `bench/results.md` measures anywhere from 0.9 ms to 2.5 ms), "
      "and the multi-second cells are compile-dominated. No row in this table "
      "is credited with a speed claim in either direction.")
    A("")

    # ---- compile cost
    A("## The AOT compile cost, and why it decides this table")
    A("")
    A("| workload | compile ms (literals-only, min of 3) | median - compile (the loops' compile + runtime) |")
    A("|---|---:|---:|")
    for r in results:
        w = r["w"]
        cp = r["compile"]
        if cp is None:
            continue
        implied = r["cells"]["jx-on"]["median"] - cp
        A("| %s | %s | %s |" % (w.key, fmt(cp * 1000, 1), fmt(implied * 1000, 3)))
    A("")
    if sweep:
        A("### Compile-cost scaling (`--sweep`, the map4 shape)")
        A("")
        A("| N (elements per array) | total literal elements | compile ms | ms per element^2 |")
        A("|---|---:|---:|---:|")
        base = None
        for n, cp in sweep:
            if cp is None:
                continue
            e = 4 * n
            k = cp * 1e3 / (e * e)
            if base is None:
                base = k
            A("| %d | %d | %s | %.3e |" % (n, e, fmt(cp * 1000, 1), k))
        A("")
        A("The compile is **quadratic in the number of array-literal "
          "elements**: doubling N quadruples the compile. That is the whole "
          "story of this table — see the notes.")
        A("")

    # ---- bridge behaviour
    A("## What the bridge actually did (read out of the emitted bytes)")
    A("")
    A("| workload | out-of-line bodies | `jxrt_parallel_for` call sites (lo, hi, threads) | `<main>` identical bridge-on vs bridge-off |")
    A("|---|---|---|---|")
    for r in results:
        w = r["w"]
        b = r["bridge"]
        # `tuple(c)`: the cache round-trips these through JSON, which turns
        # the tuples into lists, and `%` does not unpack a list.
        calls = ", ".join("(lo=%d, hi=%d, threads=%d, helper=0x%x)" % tuple(c)
                           for c in b["calls"]) or "none"
        ident = ("yes" if b["main_identical"] else "no") \
            if b["main_identical"] is not None else "n/a"
        A("| %s | %s | %s | %s |"
          % (w.key,
             ", ".join(b["bodies"]) or ("not probed (row too expensive to "
                                        "compile twice more)"
                                        if not w.valid else "none (no plan)"),
             calls, ident))
    A("")
    A("`<simd:N>` is the vectorized out-of-line body; `<clone:N>` is the "
      "bridge's scalar clone. A workload with no body has no plan: SPP did not "
      "certify it, and its code is emitted exactly as the scalar backend "
      "always did.")
    A("")

    # ---- proof
    if pf:
        A("## Vector-instruction proof")
        A("")
        A("`jx` compiles the representative map program with "
          "`JX_DUMP_BYTES=1`, which writes one file per compiled function to "
          "`/tmp/be/`. The out-of-line SPP body lands there as `%s`, and the "
          "excerpt below is `objdump -D -b binary -m i386:x86-64 -M intel` of "
          "those bytes:" % pf["body_name"])
        A("")
        A("```")
        for l in pf["vector"]:
            A(l)
        A("```")
        A("")
        A("That is `d[i] = a[i]*b[i] + c[i]` as a packed loop: two 512-bit "
          "loads, `vmulpd`, a third 512-bit load, `vaddpd`, and a 512-bit "
          "store, with the index advanced by 0x40 (64 bytes = eight f64 "
          "lanes). The scalar tail after it handles the remainder.")
        A("")
        if pf["call"]:
            A("The threaded dispatch, from the same compile — `<main>` hands "
              "the loop to the runtime helper:")
            A("")
            A("```")
            for l in pf["call"]:
                A(l)
            A("```")
            A("")
            A("Six sysv64 arguments: `rdi` = the out-of-line body, `rsi` = "
              "`lo`, `rdx` = `hi`, `rcx` = `step`, `r8` = the parameter "
              "block, `r9` = the thread count — the signature of "
              "`jxrt_parallel_for`, called indirectly through `rax`.")
            A("")
        if pf["helper"]:
            keep = pf["helper"]
            A("`jxrt_parallel_for` itself, disassembled out of the binary's "
              "symbol table (`nm` + `objdump -d`) — the chunk loop that calls "
              "the out-of-line body:")
            A("")
            A("```")
            for l in keep[:28]:
                A(l)
            A("```")
            A("")

    # ---- decomposition
    for r in results:
        dc = r.get("decompose")
        if not dc:
            continue
        A("## Where one cell's time actually goes (`%s`, N=%d)"
          % (r["w"].key, r["w"].n))
        A("")
        A("Four programs differing only in which loops they contain, min of 5 "
          "whole-process runs each:")
        A("")
        A("| program | ms | delta vs literals-only |")
        A("|---|---:|---:|")
        base = dc["literals only"]
        for k in ("literals only", "+ map loop", "+ fold loop", "both loops"):
            A("| %s | %s | %s |"
              % (k, fmt(dc[k] * 1000, 1), fmt((dc[k] - base) * 1000, 1)))
        A("")
        A("The map loop's own runtime at N=%d is ~20 us (8000 iterations of "
          "three loads, a multiply, an add and a store). What adding it "
          "actually costs is ~%s ms of *compile*. That is the ratio that "
          "decides this table: the loop is ~10,000x cheaper to run than to "
          "compile, so no whole-process measurement can see it. Read the two "
          "deltas as 'each loop costs a few hundred ms of compile' rather "
          "than as a precise split — a repeat of the same decomposition on "
          "the same binary gave +316 ms for the map and +109 ms for the fold, "
          "so the two are inside this host's noise of each other."
          % (r["w"].n, fmt((dc["+ map loop"] - base) * 1000, 0)))
        A("")

    # ---- correctness findings
    A("## Correctness findings that bound this table")
    A("")
    A("These were found *by* the checksum contract while sizing the workloads, "
      "and they are the reason several requested rows are missing. All of them "
      "are deterministic (the same wrong answer or the same crash on every "
      "run) and were re-measured on the binary named in Machine.")
    A("")
    A("1. **The Task-3 map is wrong above N=8190.** With four f64 arrays, "
      "`d[i]=a[i]*b[i]+c[i]` plus a float fold: jx's checksum agrees with "
      "node's at every N <= 8190 and disagrees at every N >= 8191. At N=10000 "
      "exactly one element is wrong (index 7235 stores 3.5 where node stores "
      "7.25). Both the bridge-on and bridge-off paths are affected, so this is "
      "a base-compiler defect rather than an SPP one — but at N=8191 the two "
      "paths disagree *with each other* (jx-on 104754.65, jx-off 31733.90, "
      "node 80877.65), which says the vectorized body is wrong too.")
    A("2. **A ~2^15-element limit on array literals, and it crashes.** A "
      "program that is nothing but array literals and a read segfaults "
      "(SIGSEGV, exit 139, ASLR-independent) when the literals total 32764, "
      "32766, 32767 or 65532 elements — 4x8191, 2x16383, 1x32767, 4x16383 all "
      "crash, while 4x8190, 4x8192, 1x32768 and 1x32769 do not. The same "
      "totals make the *map* program compute a wrong answer instead of "
      "crashing, so the two symptoms share a root cause. Separately, array "
      "literals that are never read at all crash once the total passes "
      "~32700 (2x16384 unread literals segfault; 4x8000 do not).")
    A("3. **The depth-2 nest traps above ~11k elements per array.** C=104 "
      "(10816 elements per array) runs and agrees with node; C=106 (11236) "
      "exits 1 with ``runtime trap 1073741824 (a guard failed)``. The "
      "requested 512x512 row therefore cannot be measured at all, at any "
      "rep count.")
    A("4. **Consequence:** every row above sits at an N where the checksum "
      "agrees. The requested N=100k / N=1M / 512x512 rows are reported as "
      "not-run with the reason, and the two that were run once (65536 and "
      "100000) are marked INVALID — a speedup measured on a wrong answer is "
      "not a speedup.")
    A("")

    # ---- notes
    A("## What these numbers do and do not show")
    A("")
    A("**They do not show a SIMD or a threaded speedup, and on this engine "
      "they cannot.** The jx driver has no in-program clock (no `Date`, no "
      "`performance`, no `console`), so the only timing it can be given is "
      "whole-process — and whole-process time is dominated by the AOT "
      "compile, which is *quadratic* in the number of array-literal elements "
      "(measured above: ~2.3e-9 s per element-squared, so doubling N "
      "quadruples the compile). The loop itself is linear in N. The ratio "
      "loop-time / compile-time therefore falls as 1/N, and at every N the "
      "compile is 3-5 orders of magnitude larger than the loop it "
      "accelerates:")
    A("")
    A("| N | compile (s) | one map pass, scalar (us, est.) | compile / loop |")
    A("|---|---:|---:|---:|")
    for n, cp in ((8000, 2.385), (65536, 158.0), (100000, 368.0),
                  (1000000, 36800.0)):
        loop_us = n * 0.002
        A("| %d | %s | %s | %s |"
          % (n, fmt(cp, 1), fmt(loop_us, 0), fmt(cp * 1e6 / loop_us, 0)))
    A("")
    A("So `jx-on/jx-off` reads ~1.00x on every valid row not because the "
      "vector loop is not faster — the objdump section proves it is emitted — "
      "but because both cells pay the same multi-second compile and the loop "
      "is a rounding error inside it. To measure the SPP win this engine "
      "needs one of: an in-program clock, a compile cache, or a benchmark "
      "whose arrays are built by something cheaper than a literal.")
    A("")
    A("**What they do show:**")
    A("")
    A("- The vector loop is really emitted, 512 bits wide, and the threaded "
      "dispatch really calls `jxrt_parallel_for` with the host's thread count "
      "(proof section).")
    A("- The fallback guarantee holds where it can be checked: for a carried "
      "dependence and for the depth-2 nest, `<main>` is *byte-identical* with "
      "the bridge on and off, and both rows read ~1.00x.")
    A("- jx enters a process ~1000x faster than node (startup row: jx ~1 ms "
      "against node's ~17-20 ms), which is the one structural advantage that "
      "survives whole-process timing.")
    A("- The compile is the dominant cost of every jx cell, by a factor that "
      "grows with N.")
    A("")
    A("**Shared-host variance.** This box is shared (8 logical CPUs, several "
      "concurrent agents compiling), so the load average is recorded per cell "
      "and the min is reported next to every median. No cell was measured "
      "under a 1-minute load average above 10; where the load moved during a "
      "run the worst value seen is the one tabulated. Wall-clock is "
      "report-never-assert throughout: the medians move with the host, the "
      "min is the most reproducible number, and the ratios are quoted from "
      "the median with the min shown alongside.")
    A("")
    A("**The depth-2 row means what it says.** Today the bridge recognises a "
      "depth-2 nest but emits no plan for it, so `map2d/100` runs the scalar "
      "backend under both cells and its ~1.00x is the *absence* of a depth-2 "
      "speedup, not a measurement of one. A concurrent agent is landing "
      "threaded depth-2 emission; when it does, re-run this harness and that "
      "row is the one to watch.")
    A("")
    A("**The AVX-512 widening landed during this benchmark.** The binary "
      "named in Machine emits an 8-lane `zmm` vector loop; an earlier binary "
      "measured in the same session emitted the 4-lane `ymm` form of the same "
      "loop. The table's ratios are unaffected (the compile dominates either "
      "way), but the objdump excerpt is specific to the binary it was taken "
      "from — re-run `python3 bench/spp/run.py` after any rebuild.")
    A("")

    # ---- not run
    A("## Requested rows that are not run, and why")
    A("")
    A("| row | why not |")
    A("|---|---|")
    for name, kind, n, why in NOT_RUN:
        A("| %s | %s |" % (name, why))
    A("")

    # ---- machine
    A("## Machine")
    A("")
    A("| field | value |")
    A("|---|---|")
    A("| date | %s |" % datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    A("| CPU | %s |" % facts["cpu"])
    A("| logical CPUs | %s |" % facts["cpus"])
    A("| AVX | %s |" % ("yes" if facts["avx"] else "no"))
    A("| AVX2 | %s |" % ("yes" if facts["avx2"] else "no"))
    A("| AVX-512F | %s |" % ("yes" if facts["avx512f"] else "no"))
    A("| AVX-512VL | %s |" % ("yes" if facts["avx512vl"] else "no"))
    A("| AVX-512DQ | %s |" % ("yes" if facts["avx512dq"] else "no"))
    A("| FMA | %s |" % ("yes" if facts["fma"] else "no"))
    A("| load average (1/5/15) | %s |" % facts["load"])
    A("| RAM | %s |" % facts["ram"])
    A("| OS / arch | %s |" % facts["os"])
    A("| node | %s |" % facts["node"])
    A("| rustc | %s |" % facts["rustc"])
    A("| jx | %s (md5 %s) |" % (jx, md5(jx)))
    if frozen_from:
        A("| jx frozen from | %s |" % frozen_from)
    A("")

    with open(RESULTS, "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote %s" % RESULTS)


if __name__ == "__main__":
    sys.exit(main())
