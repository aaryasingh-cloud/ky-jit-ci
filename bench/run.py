#!/usr/bin/env python3
"""
JX-IR benchmark harness.

Implements the methodology required by AGENTS.md §10:

   1. Write each benchmark as a standalone JS file with a self-timing harness.
   2. Run under V8 (d8, or node when d8 is unavailable) as the reference engine.
   3. Run under JX-IR once the compiler executes.
   4. Report median of N runs (N >= 7), discard warm-up.
   5. Compare: JX-IR vs V8, and JX-IR vs `gcc -O2` C equivalent.
   6. Pinned-set cardinality must be printed per compile and included in the
      report. (Not yet applicable: no compile exists.)

Two timing modes exist:

   * in-program (default) — the median of each benchmark's own `time_ms` line,
     which excludes process start-up. This is the classic AGENTS.md §10 mode.
   * whole-process (`--whole-process`) — the wall-clock time of the entire
     process, measured with `time.perf_counter()` around `subprocess.run`. The
     JX-IR driver `jx file.js` has no in-program timing facility (no `Date`, no
     `performance`, no `console`), so it can only ever be measured as a whole
     process. Comparing jx-whole-process against V8-in-program systematically
     favours V8 by node's ~21-24 ms start-up, so this mode also reports a
     start-up-subtracted median per engine (using a measured trivial-program
     baseline) alongside the raw numbers. Because node's whole-process
     dispersion is large (stdev 2-8 ms), whole-process mode uses N >= 15 reps.

Three comparison pairings exist, and only the first is apples-to-apples:

   * **jx port vs node on the same port** (`--node-ports`) — node runs the
     *identical* `bench/jx/` source with a `print` -> `console.log` shim
     prepended, timed whole-process exactly like jx. This is the only honest
     speed comparison for a port, and it is the primary one.
   * **jx port vs node on the V8 original** (`bench/*.js`) — the originals are
     *different programs* from the ports for fannkuch (n=10 vs n=8), nbody
     (float vs integer-scaled) and spectral (float vs integer-scaled), so their
     checksums differ and their run times are not comparable. Kept as a
     secondary column only.
   * **jx port vs `gcc -O2`** — the C baselines implement the *original*
     algorithms, so this is only valid where the port reproduces the original
     bit-for-bit (mandelbrot). Everything else is `n/a`.

Usage:
    ./run.py                          # full suite, in-program timing, N=7
    ./run.py --runs 11                # more in-program samples
    ./run.py --whole-process          # whole-process timing, N=15
    ./run.py --whole-process --jx-dir bench/jx --reps 15
                                      # jx runs the bench/jx/ ports, V8 the
                                      # bench/*.js originals, gcc the C bases
    ./run.py --whole-process --jx-dir bench/jx --node-ports --reps 15
                                      # ...and node also runs the ports, which
                                      # is the apples-to-apples comparison
    ./run.py --jx-dir bench/jx        # in-program timing, jx runs the ports
    ./run.py --engine d8              # force an engine
    ./run.py --jx /path/to/jx         # point at a JX-IR binary
    ./run.py --only mandelbrot        # a subset
    ./run.py --list                   # discovered kernels + engine files
    ./run.py --no-results             # do not rewrite results.md
    ./run.py --compile-time           # also time `cargo build` of the driver
                                      # (cold, in a scratch copy) and the
                                      # per-kernel AOT compile cost

Exit status is non-zero if any equivalent-source checksums disagree, any
benchmark is non-deterministic, or any engine fails to run a kernel.
"""

import argparse
import datetime
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)

# JS benchmarks. `c` marks the ones that have a gcc -O2 equivalent.
JS_BENCHMARKS = [
    ("mandelbrot", True),
    ("fannkuch", True),
    ("nbody", True),
    ("spectral", True),
    ("delta-blue", False),
    ("richards", False),
    ("fib", False),
    ("strings", False),
]

# A jx/node ratio within +-10% of 1.00 is reported as a tie, not as a win or
# a loss: on this shared machine that band is well inside the run-to-run
# variation of the sub-100 ms cells.
TIE_BAND = 1.10

C_EXTRA_LIBS = {
    # spectral uses sqrt(); glibc needs -lm at link time.
    "spectral": ["-lm"],
}

# Is each bench/jx/ port the *same program* as the bench/*.js original (same
# algorithm AND same amount of work)? This is what decides whether a
# jx-vs-original or jx-vs-gcc ratio means anything. A port can produce the same
# checksum as the original while doing a different amount of work (fib repeats
# 20x in the original, once in the port), so the checksum alone is not enough.
PORT_EQUIV = {
    "mandelbrot": ("faithful port",
                   "identical arithmetic, identical 8x8 grid, identical "
                   "MAX_ITER=1000 and REPEAT=6000; same checksum"),
    "fib": ("same algorithm, 1/20th the work",
            "port computes fib(30) once; the original repeats it 20x, so the "
            "checksum matches but the work does not"),
    "fannkuch": ("different program",
                 "port uses n=8 (40,320 permutations); the original and the C "
                 "baseline use n=10 (3,628,800)"),
    "nbody": ("different program",
              "port is integer-scaled fixed point over 2,000 steps; the "
              "original and the C baseline are IEEE-754 doubles"),
    "spectral": ("different program",
                 "port is integer-scaled over N=50, 100 iterations; the "
                 "original and the C baseline are IEEE-754 doubles"),
}

CHECKSUM_RE = re.compile(r"^BENCH\s+(\S+)\s+checksum=(\S+)\s*$", re.MULTILINE)
TIME_RE = re.compile(r"^BENCH\s+(\S+)\s+time_ms=([0-9.eE+-]+)\s*$", re.MULTILINE)

RUN_TIMEOUT = 300  # seconds per invocation

# Canonical build location used by this project's driver build recipe
# (`CARGO_TARGET_DIR=/mnt/temp/cargo-target cargo build --bin jx`). Checked as a
# fallback so `./run.py` finds the driver without an explicit --jx / $JX_BIN.
CARGO_TARGET_FALLBACKS = [
    "/mnt/temp/cargo-target/release/jx",
    "/mnt/temp/cargo-target/debug/jx",
]


# ---------------------------------------------------------------------------
# Engine discovery
# ---------------------------------------------------------------------------

def engine_version(cmd):
    """Return a human-readable version string for an engine command."""
    # node reports its own version plus the embedded V8 version.
    probes = [
        ["-e", "console.log(process.version + ' (V8 ' + process.versions.v8 + ')')"],
        ["--version"],
    ]
    for p in probes:
        try:
            out = subprocess.run(cmd + p, capture_output=True, text=True,
                                 timeout=30).stdout.strip()
        except Exception:
            continue
        if out:
            return out.splitlines()[0].strip()
    return "unknown"


def find_reference_engine(forced=None):
    """Prefer d8 (V8 standalone); fall back to node (also V8)."""
    if forced:
        path = shutil.which(forced) or (forced if os.path.isfile(forced) else None)
        if not path:
            sys.exit("error: requested engine %r not found" % forced)
        return [path], forced
    for name in ("d8", "v8", "node"):
        path = shutil.which(name)
        if path:
            return [path], name
    sys.exit("error: no JavaScript engine found (looked for d8, v8, node)")


def find_jx(explicit=None, allow_cargo=True):
    """Locate a JX-IR runner.

    Returns (kind, payload) where kind is 'binary', 'cargo' or None.
    """
    candidates = []
    if explicit:
        candidates.append(explicit)
    env = os.environ.get("JX_BIN")
    if env:
        candidates.append(env)
    # Honour CARGO_TARGET_DIR so a driver built with a custom target dir is
    # found without an explicit --jx.
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(os.path.join(cargo_target, "release", "jx"))
        candidates.append(os.path.join(cargo_target, "debug", "jx"))
    candidates.append(os.path.join(PROJECT_ROOT, "target", "release", "jx"))
    candidates.append(os.path.join(PROJECT_ROOT, "target", "debug", "jx"))
    candidates.extend(CARGO_TARGET_FALLBACKS)

    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return ("binary", c)

    found = shutil.which("jx")
    if found:
        return ("binary", found)

    if allow_cargo and os.path.isfile(os.path.join(PROJECT_ROOT, "src", "bin", "jx.rs")):
        return ("cargo", None)

    return (None, None)


def jx_command(kind, payload, script):
    if kind == "binary":
        return [payload, script]
    return ["cargo", "run", "--release", "--bin", "jx", "--", script]


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def median_of(xs):
    """Median of a list, or None when empty."""
    return statistics.median(xs) if xs else None


def stats_summary(xs):
    """min / median / max / sample-stdev of a list of whole-process times."""
    if not xs:
        return {"min": None, "median": None, "max": None, "stdev": None}
    return {
        "min": min(xs),
        "median": statistics.median(xs),
        "max": max(xs),
        "stdev": statistics.stdev(xs) if len(xs) > 1 else 0.0,
    }


def signal_name(rc):
    """Map a negative subprocess returncode to its signal name, else None."""
    if rc is None or rc >= 0:
        return None
    try:
        return signal.Signals(-rc).name
    except (ValueError, AttributeError):
        return "signal %d" % (-rc)


def fail_label(res):
    """A compact one-line description of why a measured cell failed."""
    rc = res.get("returncode")
    detail = (res.get("errors") or [""])[0].strip().splitlines()
    detail = detail[0][:80] if detail and detail[0] else ""
    if rc is None:
        return "FAIL (%s)" % (detail or "timeout / not run")
    sig = signal_name(rc)
    tag = "rc=%d" % rc + (" (%s)" % sig if sig else "")
    return "FAIL %s: %s" % (tag, detail) if detail else "FAIL %s" % tag


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def parse_bare_checksum(text):
    """Extract a bare-token checksum from a JX-IR port's stdout.

    The bench/jx/ ports print a single value with `print(...)` (e.g. `832040`
    or `0x...`) rather than the `BENCH <name> checksum=` protocol line. Take the
    last non-empty line's first whitespace-delimited token as the checksum.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None, None
    parts = lines[-1].split()
    return (parts[0] if parts else None), None


# Prepended to a bench/jx/ port so that `node` can run the identical source.
# The ports call `print(...)`; node provides `console.log` but not `print`.
PRINT_SHIM = "function print(x){console.log(x);}\n"


def write_print_shim(port_path, dest_dir, name):
    """Materialise a node-runnable copy of a jx port.

    The bench/jx/ ports print their result with `print(...)`, which node does
    not define. Prepending a `print` -> `console.log` shim lets node execute
    the *identical* program, which is the only apples-to-apples V8 comparison
    for a port (same source, same arithmetic, same whole-process timing).

    Returns the path of the shimmed file, or None if the port is missing.
    """
    if not os.path.isfile(port_path):
        return None
    dest = os.path.join(dest_dir, name + ".js")
    with open(port_path) as f:
        body = f.read()
    with open(dest, "w") as f:
        f.write(PRINT_SHIM)
        f.write(body)
    return dest


def checksums_agree(a, b):
    """True when two checksum tokens denote the same value.

    Numeric tokens are compared as numbers, so `0` and `0.0` (or `832040` and
    `832040.0`, or `1e21` and `1000000000000000000000`) agree even though their
    decimal renderings differ. Hex IEEE-754 bit patterns and any other
    non-numeric token fall back to an exact string comparison.
    """
    if a is None or b is None:
        return False
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def parse_output(text, bench, allow_bare=False):
    """Extract (checksum, time_ms) from a benchmark's stdout.

    With `allow_bare`, fall back to a bare-token checksum (JX-IR ports) when no
    matching `BENCH` protocol line is present.
    """
    m = CHECKSUM_RE.search(text)
    if m and m.group(1) == bench:
        t = TIME_RE.search(text)
        if t and t.group(1) == bench:
            try:
                return m.group(2), float(t.group(2))
            except ValueError:
                return m.group(2), None
        return m.group(2), None
    if allow_bare:
        return parse_bare_checksum(text)
    return None, None


def run_once(cmd, bench, cwd=None, allow_bare=False, require_checksum=True):
    """Run one invocation, timing the whole process with perf_counter().

    Returns a dict:
      ok           — process exited 0 (and produced a checksum, if required)
      checksum     — checksum token, or None
      inprog_ms    — the benchmark's own time_ms, or None
      whole_ms     — wall-clock ms of the entire subprocess.run
      returncode   — the process return code (negative if killed by a signal)
      err          — a human-readable failure reason (empty on success)
    """
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=RUN_TIMEOUT, cwd=cwd)
    except subprocess.TimeoutExpired:
        return {"ok": False, "checksum": None, "inprog_ms": None,
                "whole_ms": None, "returncode": None,
                "err": "timeout after %ds" % RUN_TIMEOUT}
    except FileNotFoundError as e:
        return {"ok": False, "checksum": None, "inprog_ms": None,
                "whole_ms": None, "returncode": None, "err": str(e)}
    whole_ms = (time.perf_counter() - t0) * 1000.0

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()
        err = tail[-800:] if tail else ""
        return {"ok": False, "checksum": None, "inprog_ms": None,
                "whole_ms": whole_ms, "returncode": proc.returncode, "err": err}

    checksum, ms = parse_output(proc.stdout, bench, allow_bare)
    if checksum is None and require_checksum:
        return {"ok": False, "checksum": None, "inprog_ms": None,
                "whole_ms": whole_ms, "returncode": proc.returncode,
                "err": "no BENCH line in output:\n" + proc.stdout[-800:]}
    return {"ok": True, "checksum": checksum, "inprog_ms": ms,
            "whole_ms": whole_ms, "returncode": proc.returncode, "err": ""}


def measure(cmd, bench, runs, cwd=None, allow_bare=False,
            require_checksum=True):
    """Run one discarded warm-up plus `runs` measured invocations.

    Every invocation is timed as a whole process; the benchmark's own time_ms
    (when present) is collected separately. Returns a dict:
      ok            — at least one measured run succeeded
      whole_times   — list of whole-process ms (measured runs only)
      inprog_times  — list of in-program time_ms values (when present)
      checksums     — list of checksum tokens (when present)
      distinct      — sorted unique checksums
      checksum      — the first checksum, or None
      errors        — list of failure reasons
      returncode    — return code of the first failing run, or None
    """
    result = {"ok": False, "whole_times": [], "inprog_times": [],
              "checksums": [], "distinct": [], "checksum": None,
              "errors": [], "returncode": None}

    warm = run_once(cmd, bench, cwd, allow_bare, require_checksum)
    if not warm["ok"]:
        result["errors"].append(warm["err"])
        result["returncode"] = warm["returncode"]
        return result

    whole_times, inprog_times, checksums = [], [], []
    n_ok = 0
    for _ in range(runs):
        r = run_once(cmd, bench, cwd, allow_bare, require_checksum)
        if not r["ok"]:
            result["errors"].append(r["err"])
            if result["returncode"] is None:
                result["returncode"] = r["returncode"]
            continue
        n_ok += 1
        whole_times.append(r["whole_ms"])
        if r["inprog_ms"] is not None:
            inprog_times.append(r["inprog_ms"])
        if r["checksum"] is not None:
            checksums.append(r["checksum"])

    if n_ok == 0:
        return result

    result.update({
        "ok": True,
        "whole_times": whole_times,
        "inprog_times": inprog_times,
        "checksums": checksums,
        "distinct": sorted(set(checksums)),
        "checksum": checksums[0] if checksums else None,
    })
    return result


# ---------------------------------------------------------------------------
# Start-up baselines (whole-process mode)
# ---------------------------------------------------------------------------

def measure_baselines(engine_cmd, jx_kind, jx_payload, have_gcc, reps):
    """Measure per-engine process start-up with a trivial program.

    Returns (baselines, trivial_dir) where baselines maps an engine id
    ('jx', 'v8', 'gcc') to the median whole-process ms of a trivial program.
    `trivial_dir` is a temporary directory the caller should remove.
    """
    trivial_dir = tempfile.mkdtemp(prefix="jx-bench-trivial-")
    baselines = {}

    if jx_kind is not None:
        p = os.path.join(trivial_dir, "trivial_jx.js")
        with open(p, "w") as f:
            f.write("print(0);\n")
        r = measure(jx_command(jx_kind, jx_payload, p), "__trivial__", reps,
                    require_checksum=False)
        baselines["jx"] = median_of(r["whole_times"])

    # `0;` is a valid no-op in both d8 and node.
    p = os.path.join(trivial_dir, "trivial_ref.js")
    with open(p, "w") as f:
        f.write("0;\n")
    r = measure(engine_cmd + [p], "__trivial__", reps, require_checksum=False)
    baselines["v8"] = median_of(r["whole_times"])

    if have_gcc:
        src = os.path.join(trivial_dir, "trivial.c")
        exe = os.path.join(trivial_dir, "trivial_c")
        with open(src, "w") as f:
            f.write("int main(void){return 0;}\n")
        proc = subprocess.run(["gcc", "-O2", "-o", exe, src],
                              capture_output=True, text=True, timeout=120)
        if proc.returncode == 0:
            r = measure([exe], "__trivial__", reps, require_checksum=False)
            baselines["gcc"] = median_of(r["whole_times"])

    return baselines, trivial_dir


# ---------------------------------------------------------------------------
# C baseline
# ---------------------------------------------------------------------------

def compile_c(name, build_dir):
    src = os.path.join(HERE, "c", name + ".c")
    if not os.path.isfile(src):
        return None, "missing %s" % src
    exe = os.path.join(build_dir, name)
    cmd = ["gcc", "-O2", "-o", exe, src] + C_EXTRA_LIBS.get(name, [])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        return None, "gcc failed:\n" + (proc.stderr or "")[-2000:]
    return exe, ""


# ---------------------------------------------------------------------------
# Compile-time cost (JX-IR is an AOT compiler; cold start is a claimed win)
# ---------------------------------------------------------------------------

# Files that make up the crate, copied into a scratch tree so a *cold* build
# can be timed without touching the project's own target directory (which
# other agents share).
CRATE_FILES = ["src", "tests", "Cargo.toml", "Cargo.lock"]

# Zeroes the outer work constant of a port so the same source compiles but
# does (essentially) no work — this isolates compile+start-up from execution.
# Only ports whose outer loop is driven by one of these named constants can be
# neutralised this way; the others are reported without a control.
REPEAT_RE = re.compile(
    r"^(\s*let\s+(?:REPEAT|steps|iters)\s*=\s*)\d+(\s*;)", re.MULTILINE)


def _timed(cmd, cwd=None, timeout=900):
    """Run `cmd`, returning (seconds, ok, tail-of-output)."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        return None, False, "timeout after %ds" % timeout
    except Exception as e:  # pragma: no cover - defensive
        return None, False, str(e)
    secs = time.perf_counter() - t0
    tail = ((proc.stdout or "") + (proc.stderr or "")).strip().splitlines()
    return secs, proc.returncode == 0, (tail[-1] if tail else "")


# Tiny synthetic programs used to separate jx's fixed compile cost from the
# part that scales with the program. Written into the scratch dir, never into
# bench/. `scalar` has no shape-bearing literal; the others do.
SHAPE_PROBES = [
    ("scalar only (no literal)", "print(0);\n"),
    ("one array literal", "let a = [0];\nprint(a[0]);\n"),
    ("one object literal", "let o = {x: 1};\nprint(o.x);\n"),
    ("ten array literals",
     "".join("let v%d = [0];\n" % i for i in range(10)) +
     "print(v0[0] + v9[0]);\n"),
    ("ten object literals",
     "".join("let v%d = {x: 1};\n" % i for i in range(10)) +
     "print(v0.x + v9.x);\n"),
]


def measure_compile_time(jx_kind, jx_payload, jx_dir, selected, reps=5):
    """Time the AOT compiler itself, separately from running its output.

    Returns a dict with:
      cold_dev / cold_release — seconds for a cold `cargo build --bin jx`
                                (fresh target dir, scratch copy of the crate)
      warm                    — seconds for the immediate no-op rebuild
      release_driver          — {name: whole-process median ms} for the ports
                                run under the freshly built --release driver,
                                so the dev-vs-release question is answered with
                                data rather than assumed
      per_kernel              — {name: {"check_ms", "total_ms", "compile_ms",
                                        "control"}}
                                where check_ms is `jx --check` (parse + lower),
                                total_ms the whole process, and compile_ms the
                                whole process of a run-neutralised copy of the
                                port (outer work constant zeroed), i.e.
                                parse + lower + codegen + start-up. `control`
                                says whether that neutralisation was possible.
      notes                   — list of human-readable caveats
    or None when there is no jx driver to measure.
    """
    if jx_kind is None:
        return None

    out = {"cold_dev": None, "cold_release": None, "warm": None,
           "release_driver": {}, "per_kernel": {}, "shape_probe": {},
           "notes": []}

    scratch = tempfile.mkdtemp(prefix="jx-bench-compile-")
    try:
        tree = os.path.join(scratch, "crate")
        os.makedirs(tree)
        for f in CRATE_FILES:
            src = os.path.join(PROJECT_ROOT, f)
            if os.path.isdir(src):
                shutil.copytree(src, os.path.join(tree, f),
                                ignore=shutil.ignore_patterns("target"))
            elif os.path.isfile(src):
                shutil.copy2(src, os.path.join(tree, f))

        built = {}
        for label, extra in (("cold_dev", []), ("cold_release", ["--release"])):
            target = os.path.join(scratch, "target-" + label)
            env = dict(os.environ, CARGO_TARGET_DIR=target)
            cmd = ["cargo", "build", "--bin", "jx", "--offline"] + extra
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      timeout=900, cwd=tree, env=env)
                secs = time.perf_counter() - t0
                ok = proc.returncode == 0
                tail = ((proc.stdout or "") + (proc.stderr or "")).strip()
            except subprocess.TimeoutExpired:
                secs, ok, tail = None, False, "timeout after 900s"
            except Exception as e:  # pragma: no cover - defensive
                secs, ok, tail = None, False, str(e)
            out[label] = secs
            exe = os.path.join(target, "release" if extra else "debug", "jx")
            if ok and os.path.isfile(exe):
                built[label] = exe
            if not ok:
                out["notes"].append("cold %s build failed: %s" % (
                    label, tail.strip().splitlines()[-1] if tail.strip() else "?"))

        # The immediate second build in the same scratch tree is a no-op: that
        # is the "already built" incremental cost.
        env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(scratch,
                                                             "target-cold_dev"))
        secs, ok, _ = _timed(["cargo", "build", "--bin", "jx", "--offline"],
                             cwd=tree, timeout=900)
        if ok:
            out["warm"] = secs

        def med_ms(cmd, n=reps):
            xs = []
            for _ in range(n):
                s, ok, _ = _timed(cmd, timeout=RUN_TIMEOUT)
                if ok and s is not None:
                    xs.append(s * 1000.0)
            return median_of(xs)

        # ---- per-kernel compile cost ---------------------------------------
        for name, _ in JS_BENCHMARKS:
            if name not in selected or jx_dir is None:
                continue
            port = os.path.join(jx_dir, name + ".js")
            if not os.path.isfile(port):
                continue

            check = med_ms(jx_command(jx_kind, jx_payload, port) + ["--check"])
            total = med_ms(jx_command(jx_kind, jx_payload, port))

            # Run-neutralised copy: same source, outer work constant = 0.
            with open(port) as f:
                body = f.read()
            neutral = REPEAT_RE.sub(lambda m: m.group(1) + "0" + m.group(2),
                                    body, count=1)
            compile_ms = None
            control = "no neutralisable outer loop constant"
            if neutral != body:
                probe = os.path.join(scratch, name + "_norun.js")
                with open(probe, "w") as f:
                    f.write(neutral)
                compile_ms = med_ms(jx_command(jx_kind, jx_payload, probe))
                control = "outer work constant zeroed"

            out["per_kernel"][name] = {
                "check_ms": check, "total_ms": total,
                "compile_ms": compile_ms, "control": control,
            }

            # Same port under the freshly built --release driver.
            if "cold_release" in built:
                out["release_driver"][name] = med_ms(
                    [built["cold_release"], port], n=3)

        # ---- fixed cost vs program shape -----------------------------------
        # Every kernel that touches an array or an object literal pays a large
        # fixed compile cost that a scalar-only program does not. These probes
        # isolate it: they are small enough that execution is negligible, so
        # the whole-process time *is* the compile cost. They are cheap, so they
        # get more reps than the kernel probes, and both min and median are
        # kept because the machine is shared.
        for label, src in SHAPE_PROBES:
            probe = os.path.join(scratch, "probe_%d.js" % len(out["shape_probe"]))
            with open(probe, "w") as f:
                f.write(src)
            cmd = jx_command(jx_kind, jx_payload, probe)
            xs = []
            for _ in range(max(reps, 15)):
                s, ok, _ = _timed(cmd, timeout=RUN_TIMEOUT)
                if ok and s is not None:
                    xs.append(s * 1000.0)
            # `jx --check` stops after parse + lower (src/bin/jx.rs:92 returns
            # before the X86Codegen loop), so pairing it with the whole-process
            # number localises the fixed literal cost to front end vs backend.
            check = med_ms(cmd + ["--check"])
            out["shape_probe"][label] = {
                "median": median_of(xs), "min": min(xs) if xs else None,
                "check_median": check,
            }
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    out["notes"].append(
        "`jx --check` covers parse + lower only; the driver has no "
        "codegen-only mode, so `compile_ms` (outer work constant zeroed) is "
        "the parse + lower + codegen + start-up figure and `total_ms - "
        "compile_ms` is the execution figure.")
    out["notes"].append(
        "These figures are at the ~1 ms floor of what `perf_counter` around "
        "`subprocess.run` can resolve on this (loaded) machine; treat them as "
        "an upper bound on compile cost, not a precise measurement.")
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def fmt(v, spec="%.1f"):
    return "n/a" if v is None else spec % v


def fmt2(v):
    return "n/a" if v is None else "%.2f" % v


def ratio(a, b):
    if a is None or b is None or b == 0:
        return "n/a"
    return "%.2fx" % (a / b)


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def gather_system_info():
    info = {
        "date": datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "cpu": cpu_model(),
        "cores": os.cpu_count(),
        "os": "%s %s" % (platform.system(), platform.release()),
        "arch": platform.machine(),
    }
    try:
        with open("/proc/loadavg") as f:
            parts = f.read().split()
        info["load"] = "%s / %s / %s (1 / 5 / 15 min)" % tuple(parts[:3])
    except (OSError, IndexError):
        pass

    gcc = shutil.which("gcc")
    if gcc:
        try:
            out = subprocess.run([gcc, "--version"], capture_output=True,
                                 text=True, timeout=30).stdout.splitlines()[0]
            info["gcc"] = out.strip()
        except Exception:
            info["gcc"] = gcc
    rustc = shutil.which("rustc")
    if rustc:
        try:
            out = subprocess.run([rustc, "--version"], capture_output=True,
                                 text=True, timeout=30).stdout.splitlines()[0]
            info["rustc"] = out.strip()
        except Exception:
            info["rustc"] = rustc
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    info["ram"] = "%.1f GiB" % (kb / 1024.0 / 1024.0)
                    break
    except (OSError, ValueError, IndexError):
        pass
    return info


def engine_display(engine_id, engine_name):
    return {"jx": "JX-IR", "v8": engine_name,
            "v8port": engine_name + "-port",
            "gcc": "gcc -O2"}[engine_id]


# ---------------------------------------------------------------------------
# --list
# ---------------------------------------------------------------------------

def do_list(args):
    """Print the discovered kernels and which engine files exist for each."""
    jx_dir = args.jx_dir
    if not jx_dir:
        default = os.path.join(HERE, "jx")
        jx_dir = default if os.path.isdir(default) else None

    print("Discovered kernels (JS_BENCHMARKS order):")
    print()
    print("%-12s %10s %10s %10s" % (
        "kernel", "V8 *.js", "jx port", "gcc *.c"))
    print("-" * 44)
    for name, has_c in JS_BENCHMARKS:
        v8_js = os.path.isfile(os.path.join(HERE, name + ".js"))
        jx_js = bool(jx_dir) and os.path.isfile(os.path.join(jx_dir, name + ".js"))
        c_src = os.path.isfile(os.path.join(HERE, "c", name + ".c"))
        print("%-12s %10s %10s %10s" % (
            name,
            "yes" if v8_js else "MISSING",
            "yes" if jx_js else "-",
            ("yes" if c_src else "-") if has_c else "-"))
    print("-" * 44)
    print()
    print("jx port dir    : %s" % (jx_dir or "(none; pass --jx-dir)"))
    print("Reference engine: %s" % (args.engine or "auto (d8 > v8 > node)"))
    jx_kind, jx_payload = find_jx(args.jx)
    if jx_kind is None:
        print("JX-IR driver   : not found")
    else:
        print("JX-IR driver   : %s" % (jx_payload or "cargo run --bin jx"))
    return 0


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------

def select_kernels(args):
    selected = [b for b, _ in JS_BENCHMARKS]
    if args.only:
        want = set(args.only)
        selected = [b for b in selected if b in want]
        unknown = want - set(selected)
        if unknown:
            sys.exit("error: unknown benchmark(s): %s" % ", ".join(sorted(unknown)))
    return selected


def resolve_jx_dir(args):
    if not args.jx_dir:
        return None
    cand = args.jx_dir if os.path.isdir(args.jx_dir) \
        else os.path.join(PROJECT_ROOT, args.jx_dir)
    if not os.path.isdir(cand):
        sys.exit("error: --jx-dir %r is not a directory" % args.jx_dir)
    return cand


def print_header(info, engine_name, engine_ver, jx_kind, jx_payload, n,
                 whole_process, jx_dir, node_ports=False):
    print("=" * 78)
    print("JX-IR benchmark suite%s" % ("  [whole-process timing]" if whole_process else ""))
    print("=" * 78)
    print("  date            : %s" % info["date"])
    print("  cpu             : %s (%d logical cpus)" % (info["cpu"], info["cores"]))
    print("  os / arch       : %s / %s" % (info["os"], info["arch"]))
    print("  reference engine: %s  [%s]" % (engine_name, engine_ver))
    if engine_name != "d8":
        print("                     (d8 unavailable; using node, which embeds V8)")
    print("  c baseline      : %s -O2" % info.get("gcc", "gcc"))
    if jx_kind is None:
        print("  jx-ir           : not yet available")
        if not os.path.isfile(os.path.join(PROJECT_ROOT, "src", "bin", "jx.rs")):
            print("                     (no src/bin/jx.rs target yet — Priority 3)")
    else:
        print("  jx-ir           : %s" % (jx_payload or "cargo run --bin jx"))
    if jx_dir:
        print("  jx kernels      : %s (ports)" % jx_dir)
    if node_ports:
        print("  v8 pairing      : %s also runs the identical ports "
              "(apples-to-apples)" % engine_name)
    if whole_process:
        print("  timing          : whole-process, %d reps + 1 discarded warm-up" % n)
    else:
        print("  runs            : %d measured + 1 discarded warm-up" % n)
    print("=" * 78)


def measure_suite(args, engine_cmd, engine_name, jx_kind, jx_payload,
                  jx_dir, c_exes, n, whole_process, shim_dir=None):
    """Measure every (kernel, engine) cell.

    Returns (cells, by_kernel, checksum_table, failures).
      cells       — flat list, kernel-major then engine order
                    jx, v8, v8port, gcc
      by_kernel   — {name: {"jx", "v8", "v8port", "gcc": res|None}}
                    "v8port" is node running the *identical* jx port source
                    (print shimmed); it only exists with --node-ports.
    """
    selected = set(select_kernels(args))
    cells = []
    by_kernel = {}
    checksum_table = []
    failures = []

    for name, has_c in JS_BENCHMARKS:
        if name not in selected:
            continue

        v8_script = os.path.join(HERE, name + ".js")

        if jx_dir is not None:
            jx_script = os.path.join(jx_dir, name + ".js")
            jx_have = os.path.isfile(jx_script)
        else:
            jx_script = v8_script
            jx_have = True

        kernel = {}

        # Reference engine (V8) on the original benchmark.
        v8_res = measure(engine_cmd + [v8_script], name, n)
        kernel["v8"] = v8_res
        if not v8_res["ok"]:
            failures.append("%s [%s]: %s" % (name, engine_name,
                                             fail_label(v8_res)))

        # Reference engine (V8) on the *identical jx port* — the only
        # apples-to-apples comparison for a port. Off unless --node-ports.
        if args.node_ports and jx_dir is not None and jx_have and shim_dir:
            port_script = write_print_shim(jx_script, shim_dir, name)
            if port_script is not None:
                v8port_res = measure(engine_cmd + [port_script], name, n,
                                     allow_bare=True)
                kernel["v8port"] = v8port_res
                v8port_na = None
                if not v8port_res["ok"]:
                    failures.append("%s [%s on port]: %s" % (
                        name, engine_name, fail_label(v8port_res)))
            else:
                kernel["v8port"] = None
                v8port_na = "port vanished"
        else:
            kernel["v8port"] = None
            v8port_na = "not requested (--node-ports)"

        # JX-IR.
        if jx_kind is None:
            kernel["jx"] = None
            jx_na = "jx not available"
        elif not jx_have:
            kernel["jx"] = None
            jx_na = "no port in %s" % jx_dir
        else:
            jx_res = measure(jx_command(jx_kind, jx_payload, jx_script), name, n,
                             allow_bare=(jx_dir is not None))
            kernel["jx"] = jx_res
            jx_na = None
            if not jx_res["ok"]:
                failures.append("%s [jx]: %s" % (name, fail_label(jx_res)))

        # gcc -O2 baseline.
        if has_c and name in c_exes:
            gcc_res = measure([c_exes[name]], name, n)
            kernel["gcc"] = gcc_res
            gcc_na = None
            if not gcc_res["ok"]:
                failures.append("%s [gcc]: %s" % (name, fail_label(gcc_res)))
        else:
            kernel["gcc"] = None
            gcc_na = "no C baseline"

        by_kernel[name] = kernel

        for eid, na in (("jx", jx_na), ("v8", None),
                        ("v8port", v8port_na), ("gcc", gcc_na)):
            cells.append({"kernel": name, "engine": eid,
                          "res": kernel[eid], "na": na})

        # ---- checksum verification -----------------------------------------
        # The primary contract is jx == node-on-the-same-port. The original
        # benchmarks are a *different program* for fannkuch/nbody/spectral, so
        # their disagreement is reported but is not a jx correctness failure.
        # Retain every engine's checksum for display, but only enforce parity
        # between executions of equivalent JS programs.  Original V8/C
        # fannkuch, nbody and spectral intentionally implement different
        # workloads from bench/jx/, so they cannot invalidate a JX port.
        if jx_dir is None:
            comparable = (("jx", "JX-IR"), ("v8", engine_name),
                          ("gcc", "gcc -O2"))
        else:
            comparable = [("jx", "JX-IR"),
                          ("v8port", engine_name + "-port")]
            if PORT_EQUIV.get(name, (None, ""))[0] == "faithful port":
                comparable.extend((("v8", engine_name), ("gcc", "gcc -O2")))
        present = []
        for eid, label in comparable:
            r = kernel[eid]
            if r is not None and r["ok"] and r["checksum"] is not None:
                present.append((label, r["checksum"]))

        distinct = sorted({ck for _, ck in present})
        match = len(distinct) <= 1
        if present and not match:
            failures.append("%s: CHECKSUM MISMATCH — %s" % (
                name, ", ".join("%s=%s" % e for e in present)))

        if kernel["jx"] is not None and kernel["jx"]["ok"] \
                and kernel["v8port"] is not None and kernel["v8port"]["ok"] \
                and not jx_matches_port(kernel):
            failures.append(
                "%s: jx and %s disagree on the identical port source "
                "(jx=%s, %s-port=%s) — the jx cell is a correctness failure, "
                "not a speed comparison" % (
                    name, engine_name, kernel["jx"]["checksum"], engine_name,
                    kernel["v8port"]["checksum"]))

        for eid, label in (("jx", "JX-IR"), ("v8", engine_name),
                           ("v8port", engine_name + "-port"),
                           ("gcc", "gcc")):
            r = kernel[eid]
            if r is not None and r["ok"] and len(r["distinct"]) > 1:
                failures.append("%s: NON-DETERMINISTIC under %s — %s" % (
                    name, label, r["distinct"]))

        def ck_display(eid):
            r = kernel[eid]
            if r is None:
                return "n/a"
            if not r["ok"]:
                return "FAIL"
            return r["checksum"] if r["checksum"] is not None else "n/a"

        checksum_table.append({
            "name": name,
            "jx": ck_display("jx"),
            "v8": ck_display("v8"),
            "v8port": ck_display("v8port"),
            "gcc": ck_display("gcc"),
            "match": match,
            "port_match": jx_matches_port(kernel),
            "orig_match": jx_agrees(kernel),
            "gcc_match": jx_matches_gcc(kernel),
        })

        # ---- per-kernel progress line --------------------------------------
        if whole_process:
            def wp(eid):
                r = kernel[eid]
                if r is None:
                    return "n/a"
                if not r["ok"]:
                    return fail_label(r)
                return "med=%7.2f" % statistics.median(r["whole_times"])
            print("  %-12s jx=%-24s v8=%-14s v8port=%-14s gcc=%s" % (
                name, wp("jx"), wp("v8"), wp("v8port"), wp("gcc")))
        else:
            def ip(eid):
                r = kernel[eid]
                if r is None:
                    return "n/a"
                if not r["ok"]:
                    return "FAIL"
                return fmt(median_of(r["inprog_times"]))
            v8_ck = kernel["v8"]["checksum"] if kernel["v8"]["ok"] else None
            print("  %-12s V8=%-10s gcc=%-10s jx=%-10s checksum=%s%s" % (
                name, ip("v8"), ip("gcc"), ip("jx"),
                v8_ck if v8_ck is not None else "n/a",
                "" if match else "   *** MISMATCH ***"))

    return cells, by_kernel, checksum_table, failures


def print_inprogram_tables(by_kernel, checksum_table, engine_name, failures):
    # ---- Comparison table --------------------------------------------------
    print()
    print("=" * 78)
    print("Comparison (median ms, warm-up discarded)")
    print("=" * 78)
    print("%-12s %12s %12s %12s %10s %10s" % (
        "benchmark", "JX-IR", "V8", "gcc -O2", "JX/V8", "JX/gcc"))
    print("-" * 78)
    for name, _ in JS_BENCHMARKS:
        if name not in by_kernel:
            continue
        k = by_kernel[name]

        def med(eid):
            r = k[eid]
            return median_of(r["inprog_times"]) if r is not None and r["ok"] else None
        print("%-12s %12s %12s %12s %10s %10s" % (
            name, fmt(med("jx")), fmt(med("v8")), fmt(med("gcc")),
            ratio(med("jx"), med("v8")), ratio(med("jx"), med("gcc"))))
    print("-" * 78)

    print_checksum_table(checksum_table)
    print_verdict(failures)


def print_checksum_table(checksum_table):
    print()
    print("=" * 78)
    print("Checksum verification")
    print("=" * 78)
    print("%-12s %22s %22s %22s %22s %6s" % (
        "benchmark", "JX-IR", "V8 (orig)", "V8 (port)", "gcc -O2", "ok"))
    print("-" * 100)
    for c in checksum_table:
        print("%-12s %22s %22s %22s %22s %6s" % (
            c["name"], c["jx"], c["v8"], c["v8port"], c["gcc"],
            "yes" if c["match"] else "NO"))
    print("-" * 100)
    print("  `V8 (orig)` runs bench/*.js; `V8 (port)` runs the identical")
    print("  bench/jx/ source. jx == V8 (port) is the correctness contract;")
    print("  jx == V8 (orig) only holds where the port is the same program.")


def print_verdict(failures):
    print()
    if failures:
        print("FAILED — %d problem(s):" % len(failures))
        for f in failures:
            print("  * %s" % f)
    else:
        print("PASSED — all equivalent-source checksums match.")


def adjusted(whole_median, baseline):
    """Start-up-subtracted median, clamped at zero."""
    if whole_median is None or baseline is None:
        return None
    return max(0.0, whole_median - baseline)


def baseline_for(engine_id, baselines):
    """Start-up baseline for an engine id.

    `v8port` is the *same* engine as `v8` (node) running a different file, so
    it shares node's start-up cost; there is no separate baseline to measure.
    """
    if engine_id == "v8port":
        return baselines.get("v8")
    return baselines.get(engine_id)


def jx_agrees(k):
    """True when the jx cell ran and its checksum equals the V8 original's.

    A jx port that runs but computes a different answer is a correctness
    failure; its wall-clock time is meaningless and must not be presented as a
    speedup. Note that the bench/*.js originals are *different programs* from
    the bench/jx/ ports for fannkuch, nbody and spectral, so a mismatch here is
    expected for those three and says nothing about jx's correctness — see
    `jx_matches_port`, which is the real correctness test.
    """
    jx = k.get("jx")
    v8 = k.get("v8")
    if jx is None or not jx["ok"] or v8 is None or not v8["ok"]:
        return False
    if jx["checksum"] is None or v8["checksum"] is None:
        return False
    return checksums_agree(jx["checksum"], v8["checksum"])


def jx_matches_port(k):
    """True when jx and node agree on the *same* port source.

    This is the only apples-to-apples correctness test: node runs the identical
    `bench/jx/` file (with a `print` -> `console.log` shim), so any disagreement
    is a genuine jx bug rather than a difference between two programs.
    """
    jx = k.get("jx")
    port = k.get("v8port")
    if jx is None or not jx["ok"] or port is None or not port["ok"]:
        return False
    if jx["checksum"] is None or port["checksum"] is None:
        return False
    return checksums_agree(jx["checksum"], port["checksum"])


def jx_matches_gcc(k):
    """True when jx's checksum equals the `gcc -O2` C baseline's.

    The C baselines implement the *original* algorithms, so this is only a
    valid speed comparison when the port reproduces the original bit-for-bit
    (mandelbrot does; the fannkuch/nbody/spectral ports are different
    programs and are excluded).
    """
    jx = k.get("jx")
    gcc = k.get("gcc")
    if jx is None or not jx["ok"] or gcc is None or not gcc["ok"]:
        return False
    if jx["checksum"] is None or gcc["checksum"] is None:
        return False
    return checksums_agree(jx["checksum"], gcc["checksum"])


def print_wholeprocess_tables(cells, by_kernel, baselines, engine_name,
                              checksum_table, failures, reps):
    print()
    print("=" * 78)
    print("Start-up baselines (trivial program, whole-process median ms, N=%d)" % reps)
    print("=" * 78)
    for eid, label in (("jx", "JX-IR"), ("v8", engine_name), ("gcc", "gcc -O2")):
        print("  %-8s %s" % (label, fmt2(baselines.get(eid))))
    print("  (a cell's `-startup` column = whole-process median minus this)")

    print()
    print("=" * 78)
    print("Whole-process timings (min / median / max / stdev ms; N=%d + warm-up)" % reps)
    print("=" * 78)
    print("%-12s %-10s %8s %8s %8s %8s %10s %10s" % (
        "kernel", "engine", "min", "median", "max", "stdev",
        "in-prog", "-startup"))
    print("-" * 78)
    for c in cells:
        name = c["kernel"]
        label = engine_display(c["engine"], engine_name)
        r = c["res"]
        if r is None:
            print("%-12s %-10s %s" % (name, label, c["na"] or "n/a"))
            continue
        if not r["ok"]:
            print("%-12s %-10s %s" % (name, label, fail_label(r)))
            continue
        s = stats_summary(r["whole_times"])
        base = baseline_for(c["engine"], baselines)
        adj = adjusted(s["median"], base)
        inprog = fmt(median_of(r["inprog_times"]))
        print("%-12s %-10s %8.2f %8.2f %8.2f %8.2f %10s %10s" % (
            name, label, s["min"], s["median"], s["max"], s["stdev"],
            inprog, fmt2(adj)))
    print("-" * 78)
    print("  engine `%s-port` = %s running the *identical* bench/jx/ port source"
          % (engine_name, engine_name))
    print("  (print -> console.log shim); it is the apples-to-apples V8 cell.")

    # ---- PRIMARY: jx vs node on the same port ------------------------------
    print()
    print("=" * 78)
    print("PRIMARY speedup — jx vs %s on the identical port (median ms)" % engine_name)
    print("=" * 78)
    print("  Only cells whose checksums agree are credited; a mismatch is a jx")
    print("  correctness failure and its time is meaningless.")
    print("%-12s %10s %10s %10s %10s %10s %s" % (
        "kernel", "jx", "%s-port" % engine_name, "raw", "-startup",
        "min-based", "verdict"))
    print("-" * 90)

    def cell_medians(k, eid):
        r = k.get(eid)
        if r is None or not r["ok"]:
            return None, None
        s = stats_summary(r["whole_times"])
        return s["median"], adjusted(s["median"], baseline_for(eid, baselines))

    for name, _ in JS_BENCHMARKS:
        if name not in by_kernel:
            continue
        k = by_kernel[name]
        ok = jx_matches_port(k)
        jx_raw, jx_adj = cell_medians(k, "jx") if ok else (None, None)
        p_raw, p_adj = cell_medians(k, "v8port")
        if ok:
            verdict = "valid"
        elif k.get("jx") is None:
            verdict = "n/a — no jx port"
        elif not (k.get("jx") and k["jx"]["ok"]):
            verdict = "n/a — jx cell FAILED"
        elif k.get("v8port") is None:
            verdict = "n/a — pass --node-ports to measure the V8 port cell"
        else:
            verdict = "n/a — checksum mismatch (jx=%s, %s-port=%s)" % (
                k["jx"]["checksum"], engine_name,
                k["v8port"]["checksum"] if k["v8port"]["ok"] else "FAIL")
        jx_min = stats_summary(k["jx"]["whole_times"])["min"] \
            if ok and k["jx"]["ok"] else None
        p_min = stats_summary(k["v8port"]["whole_times"])["min"] \
            if k.get("v8port") and k["v8port"]["ok"] else None
        print("%-12s %10s %10s %10s %10s %10s %s" % (
            name, fmt2(jx_raw), fmt2(p_raw),
            ratio(jx_raw, p_raw), ratio(jx_adj, p_adj),
            ratio(jx_min, p_min), verdict))
    print("-" * 90)
    print("  `min-based` divides the two cells' min, not their median: on this")
    print("  shared machine the median is inflated by contention that hits node")
    print("  harder than jx, so min-based is the cleaner estimate of the cost")
    print("  ratio and median-based is the pessimistic bound.")

    # ---- SECONDARY: jx vs node on the original benchmark -------------------
    print()
    print("=" * 78)
    print("SECONDARY — jx vs %s on the original bench/*.js (median ms)" % engine_name)
    print("=" * 78)
    print("  NOT apples-to-apples: the originals are different programs from the")
    print("  ports for fannkuch (n=10 vs n=8), nbody and spectral (float vs")
    print("  integer-scaled). Shown for reference only.")
    print("%-12s %10s %10s %10s %s" % (
        "kernel", "jx", "%s orig" % engine_name, "raw", "note"))
    print("-" * 78)
    for name, _ in JS_BENCHMARKS:
        if name not in by_kernel:
            continue
        k = by_kernel[name]
        ok = jx_agrees(k)
        jx_raw, _ = cell_medians(k, "jx") if ok else (None, None)
        v8_raw, _ = cell_medians(k, "v8")
        note = PORT_EQUIV.get(name, ("unknown", ""))[0]
        print("%-12s %10s %10s %10s %s" % (
            name, fmt2(jx_raw), fmt2(v8_raw), ratio(jx_raw, v8_raw), note))
    print("-" * 78)
    print("  port-vs-original equivalence:")
    for name, _ in JS_BENCHMARKS:
        if name not in by_kernel:
            continue
        if name in PORT_EQUIV:
            tag, why = PORT_EQUIV[name]
        elif by_kernel[name].get("jx") is None:
            tag, why = "no jx port exists", "nothing to compare"
        else:
            tag, why = "unknown", ""
        print("    %-12s %-32s %s" % (name, tag, why))

    # ---- jx vs gcc ---------------------------------------------------------
    print()
    print("=" * 78)
    print("jx vs gcc -O2 (median ms) — valid only where the port reproduces the")
    print("original algorithm bit-for-bit")
    print("=" * 78)
    print("%-12s %10s %10s %10s %10s %s" % (
        "kernel", "jx", "gcc -O2", "raw", "-startup", "verdict"))
    print("-" * 78)
    for name, _ in JS_BENCHMARKS:
        if name not in by_kernel:
            continue
        k = by_kernel[name]
        ok = jx_matches_gcc(k)
        jx_raw, jx_adj = cell_medians(k, "jx") if ok else (None, None)
        g_raw, g_adj = cell_medians(k, "gcc")
        if k.get("gcc") is None:
            verdict = "no C baseline"
        elif not ok:
            verdict = "n/a — checksum mismatch (jx=%s, gcc=%s)" % (
                (k["jx"]["checksum"] if k.get("jx") and k["jx"]["ok"] else "FAIL"),
                k["gcc"]["checksum"] if k["gcc"]["ok"] else "FAIL")
        else:
            verdict = "valid"
        print("%-12s %10s %10s %10s %10s %s" % (
            name, fmt2(jx_raw), fmt2(g_raw),
            ratio(jx_raw, g_raw), ratio(jx_adj, g_adj), verdict))
    print("-" * 78)

    print_checksum_table(checksum_table)
    print_verdict(failures)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="JX-IR benchmark harness")
    ap.add_argument("--runs", type=int, default=7,
                    help="in-program measured runs per benchmark (default 7, minimum 7)")
    ap.add_argument("--reps", type=int, default=15,
                    help="whole-process reps per benchmark (default 15, minimum 15)")
    ap.add_argument("--whole-process", action="store_true",
                    help="time the whole process (perf_counter around subprocess) "
                         "instead of the benchmark's own time_ms; reports "
                         "min/median/max/stdev and a start-up-subtracted median")
    ap.add_argument("--jx-dir",
                    help="directory of JX-IR ports to run in the jx column "
                         "(e.g. bench/jx); V8 still runs the bench/*.js originals")
    ap.add_argument("--node-ports", action="store_true",
                    help="also run the reference engine on the identical "
                         "bench/jx/ port source (print -> console.log shim) and "
                         "use that as the primary, apples-to-apples V8 cell")
    ap.add_argument("--compile-time", action="store_true",
                    help="also time `cargo build` of the driver (cold, in a "
                         "scratch copy of the crate) and the per-kernel AOT "
                         "compile cost, and include them in results.md")
    ap.add_argument("--list", action="store_true",
                    help="print discovered kernels and engine files, then exit")
    ap.add_argument("--engine", help="force the reference engine (d8 or node)")
    ap.add_argument("--jx", help="path to a JX-IR binary")
    ap.add_argument("--only", action="append", default=[],
                    help="run only these benchmarks (repeatable)")
    ap.add_argument("--no-c", action="store_true", help="skip the gcc -O2 baseline")
    ap.add_argument("--no-results", action="store_true",
                    help="do not rewrite bench/results.md")
    ap.add_argument("--build-dir", default=os.path.join(HERE, "build"),
                    help="where compiled C binaries go")
    args = ap.parse_args()

    if args.list:
        return do_list(args)

    if not args.whole_process and args.runs < 7:
        print("note: AGENTS.md requires N >= 7; raising --runs to 7")
        args.runs = 7
    if args.whole_process and args.reps < 15:
        print("note: whole-process mode needs N >= 15; raising --reps to 15")
        args.reps = 15

    whole_process = args.whole_process
    n = args.reps if whole_process else args.runs

    engine_cmd, engine_name = find_reference_engine(args.engine)
    engine_ver = engine_version(engine_cmd)
    jx_kind, jx_payload = find_jx(args.jx)
    jx_dir = resolve_jx_dir(args)
    select_kernels(args)  # validate --only early (exits on unknown names)

    if args.node_ports and jx_dir is None:
        sys.exit("error: --node-ports needs --jx-dir (it runs the ports)")

    info = gather_system_info()
    print_header(info, engine_name, engine_ver, jx_kind, jx_payload, n,
                 whole_process, jx_dir, args.node_ports)

    # ---- C build -----------------------------------------------------------
    c_exes = {}
    if not args.no_c:
        os.makedirs(args.build_dir, exist_ok=True)
        for name, has_c in JS_BENCHMARKS:
            if name not in set(select_kernels(args)) or not has_c:
                continue
            exe, err = compile_c(name, args.build_dir)
            if exe is None:
                print("  [warn] %s: %s" % (name, err))
            else:
                c_exes[name] = exe

    # ---- Start-up baselines (whole-process mode only) ----------------------
    baselines = {}
    trivial_dir = None
    if whole_process:
        have_gcc = (not args.no_c) and bool(c_exes)
        baselines, trivial_dir = measure_baselines(
            engine_cmd, jx_kind, jx_payload, have_gcc, n)

    # ---- Scratch dir for the print-shimmed port copies ---------------------
    shim_dir = None
    if args.node_ports:
        shim_dir = tempfile.mkdtemp(prefix="jx-bench-ports-")

    # ---- Compile-time cost (AOT cold start) --------------------------------
    compile_time = None
    if args.compile_time:
        print()
        print("Measuring compile-time cost (cold cargo build in a scratch copy,")
        print("plus per-kernel parse/lower) — this takes a minute ...")
        compile_time = measure_compile_time(
            jx_kind, jx_payload, jx_dir, set(select_kernels(args)))
        if compile_time is None:
            print("  [warn] no jx driver; compile time not measured")
        else:
            print("  cold dev build    : %s" % fmt2(compile_time["cold_dev"]))
            print("  cold release build: %s" % fmt2(compile_time["cold_release"]))
            print("  no-op rebuild     : %s" % fmt2(compile_time["warm"]))

    # ---- Measure -----------------------------------------------------------
    try:
        cells, by_kernel, checksum_table, failures = measure_suite(
            args, engine_cmd, engine_name, jx_kind, jx_payload, jx_dir,
            c_exes, n, whole_process, shim_dir)
    finally:
        if trivial_dir:
            shutil.rmtree(trivial_dir, ignore_errors=True)
        if shim_dir:
            shutil.rmtree(shim_dir, ignore_errors=True)

    # ---- Tables -------------------------------------------------------------
    if whole_process:
        print_wholeprocess_tables(cells, by_kernel, baselines, engine_name,
                                  checksum_table, failures, n)
    else:
        print_inprogram_tables(by_kernel, checksum_table, engine_name, failures)

    # ---- results.md ---------------------------------------------------------
    if not args.no_results:
        if whole_process:
            write_results_whole(info, engine_name, engine_ver, jx_kind,
                                jx_payload, jx_dir, n, cells, by_kernel,
                                baselines, checksum_table, failures,
                                node_ports=args.node_ports,
                                compile_time=compile_time)
        else:
            write_results(info, engine_name, engine_ver, jx_kind, jx_payload,
                          n, by_kernel, checksum_table, failures)
        print()
        print("results written to %s" % os.path.join(HERE, "results.md"))

    return 1 if failures else 0


# ---------------------------------------------------------------------------
# results.md writers
# ---------------------------------------------------------------------------

def _env_rows(info, engine_name, engine_ver, jx_kind, jx_payload, jx_dir):
    rows = []
    a = rows.append
    a("| Field | Value |")
    a("|---|---|")
    a("| Date | %s |" % info["date"])
    a("| CPU | %s |" % info["cpu"])
    a("| Logical CPUs | %d |" % info["cores"])
    if info.get("load"):
        a("| Load average | %s |" % info["load"])
    if info.get("ram"):
        a("| RAM | %s |" % info["ram"])
    a("| OS / arch | %s / %s |" % (info["os"], info["arch"]))
    a("| Reference engine | %s — %s |" % (engine_name, engine_ver))
    if engine_name != "d8":
        a("| Note | `d8` was not available on this machine; `node` (which embeds the same V8 engine) was used as the V8 reference. |")
    a("| C baseline | %s, `-O2` |" % info.get("gcc", "gcc"))
    if info.get("rustc"):
        a("| Rust toolchain | %s |" % info["rustc"])
    if jx_kind is None:
        a("| JX-IR | **not yet available** — no `jx` binary and no `src/bin/jx.rs` target (AGENTS.md Priority 3). |")
    else:
        a("| JX-IR | %s |" % (jx_payload or "cargo run --release --bin jx"))
    if jx_dir:
        a("| jx kernels | ports under `%s` |" % jx_dir)
    return rows


def write_results(info, engine_name, engine_ver, jx_kind, jx_payload,
                  runs, by_kernel, checksum_table, failures):
    """In-program-mode results.md (the classic AGENTS.md §10 baseline)."""
    path = os.path.join(HERE, "results.md")
    lines = []
    a = lines.append

    a("# JX-IR Benchmark Results — Baseline")
    a("")
    a("**This is the baseline all future JX-IR work is measured against.**")
    a("")

    a("## Environment")
    a("")
    for row in _env_rows(info, engine_name, engine_ver, jx_kind, jx_payload, None):
        a(row)
    a("")

    a("## Methodology")
    a("")
    a("- Each benchmark is a self-contained, self-timing JS file; it prints")
    a("  `BENCH <name> checksum=<token>` and `BENCH <name> time_ms=<float>`.")
    a("- Each engine runs the benchmark **%d times**; the first run is a" % runs)
    a("  discarded warm-up and the **median** of the remaining runs is reported.")
    a("- C kernels are compiled with `gcc -O2` and run the same way.")
    a("- Checksums must be identical across every available engine. A mismatch")
    a("  fails the run (non-zero exit status).")
    a("- Float checksums are emitted as the raw IEEE-754 bit pattern (hex) so")
    a("  that a last-bit difference is visible rather than hidden by decimal")
    a("  rounding.")
    a("- Determinism is additionally checked within each engine: every run of a")
    a("  benchmark must produce the same checksum.")
    a("")

    a("## Timings (median ms)")
    a("")
    a("| benchmark | JX-IR | V8 (%s) | gcc -O2 | JX-IR/V8 | JX-IR/gcc |" % engine_name)
    a("|---|---:|---:|---:|---:|---:|")
    for name, _ in JS_BENCHMARKS:
        if name not in by_kernel:
            continue
        k = by_kernel[name]

        def med(eid):
            r = k[eid]
            return median_of(r["inprog_times"]) if r is not None and r["ok"] else None
        a("| %s | %s | %s | %s | %s | %s |" % (
            name, fmt(med("jx")), fmt(med("v8")), fmt(med("gcc")),
            ratio(med("jx"), med("v8")), ratio(med("jx"), med("gcc"))))
    a("")

    a("## Checksums")
    a("")
    a("| benchmark | JX-IR | V8 | gcc -O2 | match |")
    a("|---|---|---|---|---|")
    for c in checksum_table:
        a("| %s | %s | %s | %s | %s |" % (
            c["name"], c["jx"], c["v8"], c["gcc"],
            "yes" if c["match"] else "**NO**"))
    a("")

    a("## Verdict")
    a("")
    if failures:
        a("**FAILED** — %d problem(s):" % len(failures))
        a("")
        for f in failures:
            a("- %s" % f)
    else:
        a("**PASSED** — all checksums match across every available engine.")
        a("")
        a("JX-IR was not available for this run, so no JX-IR column could be")
        a("measured. The V8 and `gcc -O2` columns above are the reference")
        a("baseline that JX-IR must beat (AGENTS.md §0.3: 2–5x faster than V8")
        a("on monomorphic numeric kernels, 1.1–1.3x of `gcc -O2`).")
    a("")

    a("## Notes")
    a("")
    a("- `mandelbrot` renders a fixed 8x8 ASCII grid per the benchmark spec; the")
    a("  compute budget (`MAX_ITER x REPEAT`) is what makes it measurable.")
    a("- `spectral` keeps the canonical 10 power-method iterations (which yield")
    a("  the canonical 1.274224148) and repeats the whole computation to reach a")
    a("  measurable duration.")
    a("- `fib` likewise keeps the canonical `fib(30)` and repeats it.")
    a("- `fannkuch` uses n=10 (3,628,800 permutations).")
    a("- No benchmark uses `Math.random()`; all are fully deterministic.")
    a("- Pinned-set cardinality (Readme.md §0.2, CI gate P6) cannot be reported")
    a("  yet: there is no compile to print it from.")
    a("")

    with open(path, "w") as f:
        f.write("\n".join(lines))


def write_results_whole(info, engine_name, engine_ver, jx_kind, jx_payload,
                        jx_dir, reps, cells, by_kernel, baselines,
                        checksum_table, failures, node_ports=False,
                        compile_time=None):
    """Whole-process-mode results.md."""
    path = os.path.join(HERE, "results.md")
    lines = []
    a = lines.append

    def cell_medians(k, eid):
        r = k.get(eid)
        if r is None or not r["ok"]:
            return None, None
        s = stats_summary(r["whole_times"])
        return s["median"], adjusted(s["median"], baseline_for(eid, baselines))

    ordered = [name for name, _ in JS_BENCHMARKS if name in by_kernel]
    ran = [n for n in ordered if by_kernel[n].get("jx") is not None]
    port_ok = [n for n in ran if jx_matches_port(by_kernel[n])]
    port_bad = [n for n in ran if n not in port_ok]
    orig_ok = [n for n in ran if jx_agrees(by_kernel[n])]
    gcc_ok = [n for n in ran if jx_matches_gcc(by_kernel[n])]

    a("# JX-IR Benchmark Results — Whole-Process Timing")
    a("")
    a("Generated by `run.py --whole-process`%s%s." % (
        " `--jx-dir %s`" % jx_dir if jx_dir else "",
        " `--node-ports`" if node_ports else ""))
    a("")

    # ------------------------------------------------------------------ bottom
    a("## Bottom line")
    a("")
    a("Of the **%d** jx ports present, **%d** run and produce the *same answer*"
      % (len(ran), len(port_ok)))
    a("as %s running the identical source (%s)" % (
        engine_name, ", ".join("`%s`" % n for n in port_ok) or "none"))
    if port_bad:
        a("and **%d** disagree (%s). A disagreeing cell is a jx correctness"
          % (len(port_bad), ", ".join("`%s`" % n for n in port_bad)))
        a("failure: its wall-clock time is meaningless and is **not** credited")
        a("as a speed comparison anywhere in this report.")
    else:
        a("and none disagree.")
    a("")
    a("Only the %d agreeing cell%s contribute%s a speed number below."
      % (len(port_ok), "" if len(port_ok) == 1 else "s",
         "s" if len(port_ok) == 1 else ""))
    a("")

    # The honest headline: what the valid cells actually show.
    # Each row is (kernel, jx median, node-port median, median ratio,
    #              min ratio or None). The min ratio is the least-contended
    # estimate; where it disagrees with the median ratio in direction, the
    # cell is inside this shared machine's noise and no claim is made from it.
    valid_rows = []
    for n in port_ok:
        jx_m, _ = cell_medians(by_kernel[n], "jx")
        p_m, _ = cell_medians(by_kernel[n], "v8port")
        if jx_m is not None and p_m:
            jx_min = stats_summary(by_kernel[n]["jx"]["whole_times"])["min"]
            p_min = stats_summary(
                by_kernel[n]["v8port"]["whole_times"])["min"]
            valid_rows.append((n, jx_m, p_m, jx_m / p_m,
                               (jx_min / p_min) if p_min else None))
    if valid_rows:
        a("Whole-process, jx vs %s on the same port (median ms):"
          % engine_name)
        a("")
        a("| kernel | jx | %s (same port) | jx/%s (median) | jx/%s (min) |"
          % (engine_name, engine_name, engine_name))
        a("|---|---:|---:|---:|---:|")
        for row in valid_rows:
            a("| `%s` | %.2f | %.2f | **%.2fx** | %s |" % (
                row[0], row[1], row[2], row[3],
                "%.2fx" % row[4] if row[4] is not None else "n/a"))
        a("")
        # A cell only counts as faster/slower when (a) the median ratio and
        # the min ratio agree in direction and (b) both are outside a +-10%
        # dead band around 1.00. Anything else is inside the noise of this
        # shared machine and no claim is made from it.
        def _dir(r):
            if r is None:
                return None
            if r < 1.0 / TIE_BAND:
                return "faster"
            if r > TIE_BAND:
                return "slower"
            return "tie"

        faster, slower, ambiguous = [], [], []
        for row in valid_rows:
            dmed, dmin = _dir(row[3]), _dir(row[4])
            if dmed == "faster" and dmin == "faster":
                faster.append(row)
            elif dmed == "slower" and dmin == "slower":
                slower.append(row)
            else:
                ambiguous.append(row)
        a("Read `jx/node` as *fraction of node's time*: below 1.00 means jx")
        a("is faster. A cell is only called faster or slower when the median")
        a("ratio and the min ratio agree in direction **and** both lie outside")
        a("a +-%.0f%% dead band around 1.00; anything else is a tie for"
          % ((TIE_BAND - 1.0) * 100.0))
        a("reporting purposes.")
        if faster:
            a("jx is faster on %s and slower on %s."
              % (", ".join("`%s` (%.2fx, i.e. %.1fx faster)"
                           % (row[0], row[3], 1.0 / row[3]) for row in faster),
                 ", ".join("`%s` (%.2fx, i.e. %.1fx slower)"
                           % (row[0], row[3], row[3]) for row in slower) or "nothing"))
        else:
            a("jx is slower on every valid cell (%s)."
              % ", ".join("`%s` (%.2fx, i.e. %.1fx slower)"
                          % (row[0], row[3], row[3]) for row in slower))
        if ambiguous:
            a("**Indistinguishable from a tie** — no speed claim is made for")
            a("these in either direction: %s."
              % ", ".join("`%s` (median %.2fx, min %.2fx)"
                          % (row[0], row[3],
                             row[4] if row[4] is not None else row[3])
                          for row in ambiguous))
        a("")

    # ------------------------------------------------------------------ env
    a("## Environment")
    a("")
    for row in _env_rows(info, engine_name, engine_ver, jx_kind, jx_payload,
                         jx_dir):
        a(row)
    a("")

    # --------------------------------------------------------------- methodology
    a("## Methodology")
    a("")
    a("- **Whole-process timing, and why.** Each cell is the wall-clock time of")
    a("  the entire process, measured with `time.perf_counter()` around")
    a("  `subprocess.run`. The JX-IR driver `jx file.js` has **no in-program")
    a("  timing facility** (no `Date`, no `performance`, no `console`), so it can")
    a("  only ever be measured this way. The `bench/*.js` originals self-time")
    a("  with `performance.now()`, which *excludes* node's start-up; comparing")
    a("  jx-whole-process against V8-in-program would therefore hand V8 a free")
    a("  ~%s ms head start on every cell. For the `bench/jx/` ports neither"
      % fmt(baselines.get("v8"), "%.0f"))
    a("  engine has a clock, so **whole-process vs whole-process is the honest")
    a("  pairing** and is the primary comparison here. The originals' own")
    a("  `time_ms` is kept only as the secondary `in-prog` column.")
    a("- **N = %d measured reps + 1 discarded warm-up** per (engine, kernel)."
      % reps)
    a("  N >= 15 is required because node's whole-process dispersion is large")
    a("  (stdev 2-8 ms, max-min spread 9-27 ms); N = 7 is marginal.")
    a("- **Per-cell min / median / max / stdev** are all reported, not just the")
    a("  median. The `min` column is the most reproducible number on this box:")
    a("  the machine was shared (load average %s on %d logical CPUs, several"
      % (info.get("load", "n/a"), info["cores"]))
    a("  other agents compiling concurrently), which inflates the median and")
    a("  the stdev well above the 2-8 ms the whole-process mode was designed")
    a("  for. Every ratio below is therefore quoted from the median, with the")
    a("  min shown alongside so the reader can see the uncontended case.")
    a("- **Start-up baselines.** A trivial program is measured per engine at the")
    a("  start of the run; the `-startup` column is the whole-process median")
    a("  minus that baseline (clamped at zero). This is a *secondary* view: it")
    a("  assumes start-up is a pure additive constant, which is only")
    a("  approximately true, and it cannot recover the V8 warm-up curve")
    a("  (Ignition -> Sparkplug -> Maglev -> TurboFan) that a long-running")
    a("  process would amortise.")
    a("- **Checksums — the apples-to-apples fix.** The `bench/*.js` originals are")
    a("  *different programs* from the `bench/jx/` ports for `fannkuch` (n=10 vs")
    a("  n=8), `nbody` (float vs integer-scaled) and `spectral` (float vs")
    a("  integer-scaled). Comparing a port's checksum against the original's is")
    a("  therefore meaningless. With `--node-ports`, %s runs the **identical**"
      % engine_name)
    a("  `bench/jx/` source (a `print` -> `console.log` shim is prepended; the")
    a("  ports are otherwise untouched) and that is the checksum contract.")
    a("- **A cell is credited with a speed number only when its checksums")
    a("  agree.** Everything else is `n/a — checksum mismatch` with both values")
    a("  printed, so the reader can see the disagreement rather than trust a")
    a("  ratio.")
    a("- A cell whose process exits non-zero or times out is `FAIL` (with its")
    a("  exit code); it never aborts the run.")
    a("- `node --allow-natives-syntax` is accepted but exposes no natives on this")
    a("  build, so V8 warm-up cannot be forced programmatically; it comes from a")
    a("  discarded warm-up run plus the kernels' own internal repeat loops.")
    a("- **The jx driver measured here is a `cargo build` (dev) binary**")
    a("  (`opt-level = 1`), per this project's driver build recipe. A")
    a("  `--release` build of the *compiler* was also measured and changes none")
    a("  of the conclusions (see Compile-time cost).")
    a("")

    # ------------------------------------------------------------- baselines
    a("## Start-up baselines (trivial program, whole-process median ms, N=%d)"
      % reps)
    a("")
    a("| engine | baseline ms |")
    a("|---|---:|")
    for eid, label in (("jx", "JX-IR"), ("v8", engine_name), ("gcc", "gcc -O2")):
        a("| %s | %s |" % (label, fmt2(baselines.get(eid))))
    a("")
    a("A cell's `-startup` column = whole-process median minus this. jx starts")
    a("**%sx faster than %s** (%s ms vs %s ms) and is in the same class as a"
      % (fmt((baselines.get("v8") or 0) / (baselines.get("jx") or 1), "%.1f"),
         engine_name, fmt2(baselines.get("jx")), fmt2(baselines.get("v8"))))
    a("`gcc -O2` binary (%s ms vs %s ms) — jx pays essentially nothing to"
      % (fmt2(baselines.get("jx")), fmt2(baselines.get("gcc"))))
    a("enter, which is the one place where the AOT design shows through")
    a("unambiguously in this data. (Both sub-2 ms baselines are at this")
    a("machine's noise floor: across repeated runs of this harness the `gcc`")
    a("baseline has been measured anywhere from 0.40 ms to 1.62 ms, so treat")
    a("the jx/gcc start-up comparison as \"both are ~1 ms\", not as a ratio.)")
    a("")

    # ---------------------------------------------------------------- timings
    a("## Whole-process timings (min / median / max / stdev ms; N=%d)" % reps)
    a("")
    a("| kernel | engine | min | median | max | stdev | in-prog | -startup |")
    a("|---|---|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        name = c["kernel"]
        label = engine_display(c["engine"], engine_name)
        r = c["res"]
        if r is None:
            a("| %s | %s | %s |" % (name, label, c["na"] or "n/a"))
            continue
        if not r["ok"]:
            a("| %s | %s | %s |" % (name, label, fail_label(r)))
            continue
        s = stats_summary(r["whole_times"])
        adj = adjusted(s["median"], baseline_for(c["engine"], baselines))
        a("| %s | %s | %.2f | %.2f | %.2f | %.2f | %s | %s |" % (
            name, label, s["min"], s["median"], s["max"], s["stdev"],
            fmt(median_of(r["inprog_times"])), fmt2(adj)))
    a("")
    a("`%s-port` = %s running the **identical** `bench/jx/` source; it is the"
      % (engine_name, engine_name))
    a("apples-to-apples V8 cell. `in-prog` is the benchmark's own `time_ms`,")
    a("which only the `bench/*.js` originals emit.")
    a("")

    # ------------------------------------------------------- PRIMARY speedup
    a("## PRIMARY — jx vs %s on the identical port (median ms)" % engine_name)
    a("")
    a("The only apples-to-apples V8 comparison. A cell is credited **only** when")
    a("jx and %s agree on the checksum; a mismatch is a jx correctness failure"
      % engine_name)
    a("and its time is meaningless.")
    a("")
    a("| kernel | jx | %s-port | jx/%s raw | jx/%s -startup | jx/%s min-based | verdict |"
      % (engine_name, engine_name, engine_name, engine_name))
    a("|---|---:|---:|---:|---:|---:|---|")
    for name in ordered:
        k = by_kernel[name]
        ok = jx_matches_port(k)
        jx_raw, jx_adj = cell_medians(k, "jx") if ok else (None, None)
        p_raw, p_adj = cell_medians(k, "v8port")
        # The min is the least-contended observation, so on a shared machine it
        # is the cleaner estimate of the underlying cost ratio.
        jx_min = stats_summary(k["jx"]["whole_times"])["min"] \
            if ok and k["jx"]["ok"] else None
        p_min = stats_summary(k["v8port"]["whole_times"])["min"] \
            if k.get("v8port") and k["v8port"]["ok"] else None
        if ok:
            verdict = "valid"
        elif k.get("jx") is None:
            verdict = "n/a — no jx port"
        elif not (k.get("jx") and k["jx"]["ok"]):
            verdict = "n/a — jx cell FAILED"
        elif k.get("v8port") is None:
            verdict = "n/a — pass `--node-ports` to measure the V8 port cell"
        else:
            verdict = "n/a — checksum mismatch (jx=%s, %s-port=%s)" % (
                k["jx"]["checksum"], engine_name,
                k["v8port"]["checksum"] if k["v8port"]["ok"] else "FAIL")
        a("| %s | %s | %s | %s | %s | %s | %s |" % (
            name, fmt2(jx_raw), fmt2(p_raw),
            ratio(jx_raw, p_raw), ratio(jx_adj, p_adj),
            ratio(jx_min, p_min), verdict))
    a("")
    a("`min-based` divides the two cells' **min** rather than their median. On")
    a("this shared machine the median is inflated by contention that hits the")
    a("two engines differently (node's start-up is far more sensitive to CPU")
    a("pressure than jx's), so the min-based ratio is the cleaner estimate of")
    a("the underlying cost ratio and the median-based one is the pessimistic")
    a("bound. Where the two disagree in direction, the cell is inside the")
    a("noise and no claim should be made from it.")
    a("")

    # ----------------------------------------------------- SECONDARY speedup
    a("## SECONDARY — jx vs %s on the original `bench/*.js` (median ms)"
      % engine_name)
    a("")
    a("**Not apples-to-apples.** The originals are different programs from the")
    a("ports for `fannkuch` (n=10 vs n=8), `nbody` (float vs integer-scaled) and")
    a("`spectral` (float vs integer-scaled), so a ratio here compares different")
    a("amounts of work. Shown only because it is the comparison the harness")
    a("historically made.")
    a("")
    a("| kernel | jx | %s orig | jx/%s raw | note |"
      % (engine_name, engine_name))
    a("|---|---:|---:|---:|---|")
    for name in ordered:
        k = by_kernel[name]
        ok = jx_agrees(k)
        jx_raw, _ = cell_medians(k, "jx") if ok else (None, None)
        v8_raw, _ = cell_medians(k, "v8")
        note = PORT_EQUIV.get(name, ("unknown", ""))[0]
        a("| %s | %s | %s | %s | %s |" % (
            name, fmt2(jx_raw), fmt2(v8_raw), ratio(jx_raw, v8_raw), note))
    a("")
    a("Port-vs-original equivalence, kernel by kernel:")
    a("")
    for name in ordered:
        if name in PORT_EQUIV:
            tag, why = PORT_EQUIV[name]
        elif by_kernel[name].get("jx") is None:
            tag, why = "no jx port exists", "nothing to compare"
        else:
            tag, why = "unknown", ""
        a("- `%s` — **%s**: %s." % (name, tag, why))
    a("")

    # -------------------------------------------------------------- jx vs gcc
    a("## jx vs `gcc -O2` (median ms)")
    a("")
    a("The C baselines implement the *original* algorithms, so this is a valid")
    a("comparison only where the port reproduces the original bit-for-bit")
    a("(`mandelbrot` does; the `fannkuch` / `nbody` / `spectral` ports are")
    a("different programs and are excluded).")
    a("")
    a("| kernel | jx | gcc -O2 | jx/gcc raw | jx/gcc -startup | verdict |")
    a("|---|---:|---:|---:|---:|---|")
    for name in ordered:
        k = by_kernel[name]
        ok = jx_matches_gcc(k)
        jx_raw, jx_adj = cell_medians(k, "jx") if ok else (None, None)
        g_raw, g_adj = cell_medians(k, "gcc")
        if k.get("gcc") is None:
            verdict = "no C baseline"
        elif not ok:
            verdict = "n/a — checksum mismatch (jx=%s, gcc=%s)" % (
                k["jx"]["checksum"] if k.get("jx") and k["jx"]["ok"] else "FAIL",
                k["gcc"]["checksum"] if k["gcc"]["ok"] else "FAIL")
        else:
            verdict = "valid"
        a("| %s | %s | %s | %s | %s | %s |" % (
            name, fmt2(jx_raw), fmt2(g_raw),
            ratio(jx_raw, g_raw), ratio(jx_adj, g_adj), verdict))
    a("")

    # ------------------------------------------------------------- checksums
    a("## Checksums")
    a("")
    a("| benchmark | JX-IR | %s (orig) | %s (port) | gcc -O2 | all agree |"
      % (engine_name, engine_name))
    a("|---|---|---|---|---|---|")
    for c in checksum_table:
        a("| %s | %s | %s | %s | %s | %s |" % (
            c["name"], c["jx"], c["v8"], c["v8port"], c["gcc"],
            "yes" if c["match"] else "**NO**"))
    a("")
    a("`jx` == `%s (port)` is the correctness contract. `jx` == `%s (orig)`"
      % (engine_name, engine_name))
    a("holds only where the port is the same program as the original")
    a("(%s)." % (", ".join("`%s`" % n for n in orig_ok) or "none"))
    a("")

    # ---------------------------------------------------------- compile time
    a("## Compile-time cost")
    a("")
    if compile_time is None:
        a("Not measured (pass `--compile-time`).")
        a("")
    else:
        a("JX-IR is an AOT compiler and AGENTS.md §0.3 claims **50-100x faster")
        a("cold start** than V8, so the cost of producing the code is reported")
        a("separately from the cost of running it.")
        a("")
        a("| measurement | seconds |")
        a("|---|---:|")
        a("| cold `cargo build --bin jx` (dev profile, fresh target dir) | %s |"
          % fmt2(compile_time["cold_dev"]))
        a("| cold `cargo build --bin jx --release` (fresh target dir) | %s |"
          % fmt2(compile_time["cold_release"]))
        a("| immediate no-op rebuild (dev, same target dir) | %s |"
          % fmt2(compile_time["warm"]))
        a("")
        a("The cold builds were run in a scratch copy of the crate with a fresh")
        a("`CARGO_TARGET_DIR`, so they include the dependency build and do not")
        a("disturb the shared target directory. Each row is a **single**")
        a("measurement, and this machine's load varies by more than 2x between")
        a("runs: across repeated runs of this harness the cold dev build has")
        a("been observed anywhere from ~10 s to ~24 s and the cold release build")
        a("from ~15 s to ~27 s. Treat the two cold rows as order-of-10-to-25 s,")
        a("not as precise figures; the *ordering* (release slower than dev,")
        a("both far above the no-op rebuild) is stable.")
        a("")
        a("### Per-kernel compile cost (ms, median of %d)" % 5)
        a("")
        a("| kernel | `jx --check` (parse+lower) | whole process | run-neutralised (compile+codegen+startup) | control used |")
        a("|---|---:|---:|---:|---|")
        for name in ordered:
            pk = compile_time["per_kernel"].get(name)
            if pk is None:
                continue
            a("| %s | %s | %s | %s | %s |" % (
                name, fmt2(pk["check_ms"]), fmt2(pk["total_ms"]),
                fmt2(pk["compile_ms"]), pk["control"]))
        a("")
        if compile_time["release_driver"]:
            a("### Dev vs `--release` driver (whole-process median ms, N=3)")
            a("")
            a("The generated code is emitted by the same `X86Codegen` either")
            a("way, so rustc's optimisation level should not matter. Measured")
            a("rather than assumed:")
            a("")
            a("| kernel | dev driver | release driver |")
            a("|---|---:|---:|")
            for name in ordered:
                rel = compile_time["release_driver"].get(name)
                if rel is None:
                    continue
                pk = compile_time["per_kernel"].get(name) or {}
                a("| %s | %s | %s |" % (name, fmt2(pk.get("total_ms")),
                                        fmt2(rel)))
            a("")
        for note in compile_time["notes"]:
            a("- %s" % note)
        a("")
        if compile_time["shape_probe"]:
            a("### Fixed compile cost vs program shape (whole-process ms)")
            a("")
            a("Every one of these programs is small enough that execution is")
            a("negligible, so the whole-process time **is** the compile cost.")
            a("They exist to separate jx's fixed cost from the part that scales")
            a("with the program:")
            a("")
            a("| program | `jx --check` (parse+lower) | whole process (parse+lower+codegen+run) |")
            a("|---|---:|---:|")
            for label, _ in SHAPE_PROBES:
                v = compile_time["shape_probe"].get(label) or {}
                a("| %s | %s | %s |" % (label, fmt2(v.get("check_median")),
                                        fmt2(v.get("median"))))
            a("")
            a("`jx --check` returns before the `X86Codegen` loop")
            a("(`src/bin/jx.rs:92`), so the gap between the two columns is the")
            a("backend's cost. **That gap is where the fixed literal cost")
            a("lives**: parse + lower is flat across all five programs, while")
            a("the whole-process time jumps by ~30 ms the moment the source")
            a("contains a single array or object literal.")
            a("")
            scalar = compile_time["shape_probe"].get(SHAPE_PROBES[0][0]) or {}
            withshape = compile_time["shape_probe"].get(SHAPE_PROBES[1][0]) or {}
            ten = compile_time["shape_probe"].get(SHAPE_PROBES[3][0]) or {}
            if scalar.get("min") is not None and withshape.get("min") is not None:
                a("**This is the headline compile-time result.** A scalar-only")
                a("program compiles in ~%s ms (min %s ms), but the moment the"
                  % (fmt2(scalar.get("median")), fmt2(scalar.get("min"))))
                a("source contains a single array or object literal the cost")
                a("jumps to ~%s ms (min %s ms) — a fixed ~%s ms that does *not*"
                  % (fmt2(withshape.get("median")),
                     fmt2(withshape.get("min")),
                     fmt2(withshape.get("min") - scalar.get("min"))))
                a("scale with the number of literals (ten literals cost about")
                a("the same as one: min %s ms). That fixed cost dominates the"
                  % fmt2(ten.get("min")))
                a("compile time of `fannkuch`, `nbody` and `spectral`, which are")
                a("all array-based, and it is the number that matters for the")
                a("§0.3 cold-start claim.")
                a("")
        mb = compile_time["per_kernel"].get("mandelbrot", {})
        if mb.get("compile_ms") is not None:
            a("**Correction to an earlier observation.** A previous agent")
            a("reported that a lowering fixed-point probe raised `mandelbrot`'s")
            a("*compile* time from ~2.95 s to ~3.08 s. Those numbers are **not**")
            a("a compile time. `mandelbrot`'s whole-process time is ~%s ms, but"
              % fmt2(mb.get("total_ms")))
            a("the run-neutralised copy of the same source (outer `REPEAT`")
            a("constant set to 0) completes in **%s ms**, so compilation is"
              % fmt2(mb.get("compile_ms")))
            a("~%s ms — about %s of the total — and the ~2.5 s is"
              % (fmt2(mb.get("compile_ms")),
                 fmt(100.0 * (mb.get("compile_ms") or 0) /
                     (mb.get("total_ms") or 1), "%.3f") + "%"))
            a("**execution**. (`jx --check` on the same file, parse + lower")
            a("only, is %s ms.) Whatever the lowering probe changed, it changed"
              % fmt2(mb.get("check_ms")))
            a("generated-code quality, not compile time.")
            a("")
            a("The same control says the opposite about the array-based ports:")
            a("for `nbody` and `spectral` the run-neutralised copy still takes")
            a("~30 ms, i.e. **compile dominates their whole-process time and")
            a("execution is a few ms**. Their `jx` column is therefore mostly a")
            a("measurement of the compiler, not of the code it produced.")
            a("")

    # ------------------------------------------------------------ bottom line
    a("## What these numbers do and do not show")
    a("")
    a("**They do show:**")
    a("")
    a("- jx's process start-up is ~%s ms against %s's ~%s ms and `gcc -O2`'s"
      % (fmt2(baselines.get("jx")), engine_name,
         fmt2(baselines.get("v8"))))
    a("  ~%s ms. On any kernel whose real work is small, that alone decides the"
      % fmt2(baselines.get("gcc")))
    a("  whole-process comparison, and it decides it in jx's favour. This is the")
    a("  one unambiguous, structural advantage visible in this data.")
    if port_ok:
        a("- On the %d kernel%s where jx and %s agree on the answer, jx's"
          % (len(port_ok), "" if len(port_ok) == 1 else "s", engine_name))
        solid_faster = [row for row in valid_rows
                        if row[3] < 1.0 / TIE_BAND
                        and row[4] is not None and row[4] < 1.0 / TIE_BAND]
        a("  generated code is %s." % (
            "faster than V8 on %s" % ", ".join(
                "`%s` (jx/node = %.2fx, i.e. %.1fx faster)"
                % (row[0], row[3], 1.0 / row[3]) for row in solid_faster)
            if solid_faster else
            "not faster than V8 on any of them"))
        noisy = [row for row in valid_rows
                 if row not in solid_faster and row[3] < 1.0
                 and row[4] is not None and row[4] < 1.0]
        if noisy:
            a("  (%s look%s faster on the median but the min ratio goes the"
              % (", ".join("`%s`" % row[0] for row in noisy),
                 "s" if len(noisy) == 1 else ""))
            a("  other way, so %s inside this machine's noise.)"
              % ("it is" if len(noisy) == 1 else "they are"))
    if compile_time and compile_time.get("shape_probe"):
        scalar = (compile_time["shape_probe"].get(SHAPE_PROBES[0][0]) or {})
        shaped = (compile_time["shape_probe"].get(SHAPE_PROBES[1][0]) or {})
        if scalar.get("min") is not None and shaped.get("min") is not None:
            a("- **jx's compile cost has a large fixed component triggered by")
            a("  shapes.** A scalar-only program compiles in ~%s ms; the same"
              % fmt2(scalar.get("min")))
            a("  program with one array literal takes ~%s ms, and ten literals"
              % fmt2(shaped.get("min")))
            a("  cost about the same. It sits in the **backend**, not the front")
            a("  end: `jx --check` (parse + lower) is flat across all five shape")
            a("  probes, so the jump appears only once `X86Codegen` runs. For the")
            a("  array-based ports (`fannkuch`, `nbody`, `spectral`) that fixed")
            a("  cost is most of the whole-process time — their `jx` column")
            a("  measures the compiler, not the code it emitted.")
    a("")
    a("**They do not show:**")
    a("")
    a("- **Any kernel-level speed conclusion for the sub-100 ms kernels.** With")
    a("  %s's ~%s ms start-up against jx's ~%s ms, a whole-process ratio on a"
      % (engine_name, fmt(baselines.get("v8"), "%.0f"),
         fmt(baselines.get("jx"), "%.1f")))
    a("  kernel that runs in tens of milliseconds is mostly a measurement of")
    a("  process spawn, not of code. The `-startup` column removes the constant")
    a("  but not the distortion, and it cannot restore the V8 tiering curve that")
    a("  a longer run would amortise.")
    a("- **A V8-vs-jx codegen comparison at all for `fannkuch`, `nbody` and")
    a("  `spectral`**: the ports are different programs from the originals (and")
    a("  from the C baselines), so no ratio in either direction is meaningful.")
    a("- **Anything about AGENTS.md §0.3's 2-5x-vs-V8 claim.** The kernels that")
    a("  would test it (`delta-blue`, `richards`, `strings`) have no jx port at")
    a("  all, and the ports that do exist are sized so that they finish in tens")
    a("  of milliseconds — far too short to separate codegen from start-up.")
    a("- **The pinned-set metric** (Readme.md §0.2, CI gate P6). The driver does")
    a("  not print `hot_path_pins`, so the metric that AGENTS.md calls \"the only")
    a("  performance number that matters\" is not measurable from outside.")
    a("")
    a("**In one sentence:** the only defensible kernel-level statement from this")
    a("run is the `mandelbrot` comparison — the one port long enough to dominate")
    a("its own start-up, and the one whose algorithm matches both the V8 original")
    a("and the C baseline — and it says jx's generated code is currently")
    mb_row = next((r for r in valid_rows if r[0] == "mandelbrot"), None)
    if mb_row is not None:
        mb_gcc = ((cell_medians(by_kernel["mandelbrot"], "jx")[0] or 0) /
                  (cell_medians(by_kernel["mandelbrot"], "gcc")[0] or 1))
        a("**%.1fx slower than V8** (jx/node = %.2fx on the median, %.2fx on"
          % (mb_row[3], mb_row[3], mb_row[4] or mb_row[3]))
        a("the min) and **%.1fx slower than `gcc -O2`**, not faster. AGENTS.md"
          % mb_gcc)
        a("§0.3 claims 1.1–1.3x of `gcc -O2` and **2–5x faster than V8** on")
        a("monomorphic numeric kernels; `mandelbrot` is exactly that workload")
        a("and it misses both halves of the contract by roughly %dx. Everything"
          % round(mb_gcc))
        a("else here is a start-up measurement, a compile-cost measurement, or")
        a("a checksum mismatch.")
    else:
        a("not measurable, because no cell is both correct and long enough;")
        a("everything else here is either a start-up measurement or a checksum")
        a("mismatch.")
    a("")

    # ---------------------------------------------------------------- verdict
    a("## Verdict")
    a("")
    if failures:
        a("**FAILED** — %d problem(s):" % len(failures))
        a("")
        for f in failures:
            a("- %s" % f)
    else:
        a("**PASSED** — all checksums match across every available engine.")
    a("")

    with open(path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
