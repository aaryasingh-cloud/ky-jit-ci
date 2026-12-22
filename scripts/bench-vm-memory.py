#!/usr/bin/env python3
"""Strict JX-VM/RSS/anonymous-PSS sample harness (Linux, one fresh process/run).

Examples:
  python3 scripts/bench-vm-memory.py --engine jx --binary /path/jx \
    --script /path/richards-50000.js --expected-checksum 1897599992 --cpu 11 --repeat 5
  python3 scripts/bench-vm-memory.py --engine node --script /path/richards-50000.js

VmHWM uses GNU time(1) child wait4(ru_maxrss) for *short* processes; sampled Pss_Anon is
not a guaranteed global peak and can be unavailable when the process exits
between polls. Peak RSS and sampled anon-PSS need not occur at the same time.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import signal
import shutil
import subprocess
import tempfile
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--engine', choices=['jx','node','jitless','quickjs'], required=True)
p.add_argument('--binary', type=pathlib.Path)
p.add_argument('--script', type=pathlib.Path, required=True)
p.add_argument('--expected-checksum')
p.add_argument('--repeat', type=int, default=3)
p.add_argument('--cpu', type=int)
p.add_argument('--timeout', type=float, default=180.0)
p.add_argument('--sample-interval', type=float, default=0.018)
a = p.parse_args()
if a.engine == 'jx' and not a.binary: p.error('--binary is required for JX')
if not a.script.is_file(): p.error('script missing')
if a.repeat < 1 or a.timeout <= 0 or a.sample_interval <= 0: p.error('invalid bounds')
binpath = str(a.binary) if a.binary else shutil.which('qjs' if a.engine == 'quickjs' else 'node')
if not binpath or not os.access(binpath, os.X_OK): p.error('engine executable unavailable')
sha = hashlib.sha256(pathlib.Path(binpath).read_bytes()).hexdigest()
cmd = [binpath]
if a.engine == 'jitless': cmd.append('--jitless')
if a.engine == 'jx': cmd.append('--tier=vm-only')
cmd.append(str(a.script))
if a.cpu is not None: cmd = ['taskset','-c',str(a.cpu)] + cmd
cmd = ['nice','-n','19'] + cmd


def sample(pid):
    v = {}
    try:
        for file, names in [(f'/proc/{pid}/status', ('VmHWM','VmRSS')),
                            (f'/proc/{pid}/smaps_rollup', ('Pss','Pss_Anon','Pss_File','Rss'))]:
            with open(file) as f:
                for line in f:
                    key, sep, tail = line.partition(':')
                    if sep and key in names: v[key] = int(tail.split()[0])
    except (OSError, ValueError, IndexError): pass
    return v


for trial in range(a.repeat):
    # GNU time is deliberately an intermediate parent: os.wait4() directly on
    # a Python-spawned guest can report inherited Python high-water RSS (~60 MiB)
    # rather than the VM's own ~17 MiB. The external time(1) parent resets
    # rusage for its guest correctly, as independently checked against shell.
    with tempfile.TemporaryFile(mode='w+t') as logfile, \
            tempfile.NamedTemporaryFile(mode='r+') as usagefile:
        wrapped = ['/usr/bin/time','-o', usagefile.name,'-f','%M'] + cmd
        start = time.perf_counter()
        proc = subprocess.Popen(wrapped, stdout=logfile,
                                stderr=subprocess.STDOUT, start_new_session=True)
        peaks = {}
        samples = 0
        did_timeout = False
        while proc.poll() is None:
            child = proc.pid
            try:
                with open(f'/proc/{proc.pid}/task/{proc.pid}/children') as f:
                    ids = f.read().split()
                if ids: child = int(ids[0])
            except (OSError, ValueError): pass
            for k, v in sample(child).items(): peaks[k] = max(peaks.get(k, 0), v)
            samples += 1
            if time.perf_counter() - start > a.timeout:
                os.killpg(proc.pid, signal.SIGKILL)
                did_timeout = True
            time.sleep(a.sample_interval)
        rc = proc.wait()
        elapsed = time.perf_counter() - start
        usagefile.seek(0)
        time_output = usagefile.read().strip()
        if time_output and not did_timeout:
            try:
                time_peak = int(time_output.splitlines()[-1])
                peaks['VmHWM'] = time_peak
            except ValueError: pass
        logfile.seek(0)
        out = logfile.read()
    checksum = re.search(r'(?:BENCH \S+ )?checksum=([^\r\n]+)', out)
    guest = re.search(r'(?:BENCH \S+ )?time_ms=([^\r\n]+)', out)
    tier_ok = a.engine != 'jx' or ('JX-TIER-ENTER: vm' in out and 'JX-TIER: vm' in out)
    actual_checksum = checksum.group(1).strip() if checksum else None
    valid = (rc == 0 and not did_timeout and tier_ok
             and (a.expected_checksum is None or actual_checksum == a.expected_checksum))
    result = dict(engine=a.engine, trial=trial, binary_sha256=sha, script=str(a.script),
                  checksum=actual_checksum, expected_checksum=a.expected_checksum,
                  guest_ms=guest.group(1) if guest else None,
                  wall_ms=round(elapsed * 1000, 3), exit_code=rc,
                  timeout=did_timeout, strict_vm_completion=tier_ok,
                  peak_rss_kib=peaks.get('VmHWM'),
                  max_sampled_pss_anon_kib=peaks.get('Pss_Anon'),
                  max_sampled_pss_file_kib=peaks.get('Pss_File'),
                  samples=samples, valid=valid, output_tail=out[-240:])
    print(json.dumps(result), flush=True)
    if not valid: raise SystemExit(1)
