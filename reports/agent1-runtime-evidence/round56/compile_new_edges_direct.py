from pathlib import Path
import subprocess,hashlib,json
r=Path('/root/extraction/dataset/data/ky-jit/ir')
e=r/'reports/agent1-runtime-evidence/round56'
build=Path('/mnt/sharedata/cargo-target/debug/build')
lib=build/'jx-ir/90c653278240b3f0/out/libjx_ir.rlib'
test=r/'tests/agent1_round56_vm_ordinary_trace_contract.rs'
executable=e/'agent1-round56-physical-edge-direct-tests'
cmd=['/root/.cargo/bin/rustc','--edition=2021','--test',str(test),
     '--extern',f'jx_ir={lib}','-o',str(executable)]
for path in sorted(build.glob('*/*/out')):
    cmd += ['-L',f'dependency={path}']
    if any(path.glob('*.a')):cmd += ['-L',f'native={path}']
meta={'source_sha256':hashlib.sha256(test.read_bytes()).hexdigest(),
      'rlib_sha256':hashlib.sha256(lib.read_bytes()).hexdigest(),
      'rlib_path':str(lib),'target':str(executable)}
(e/'new-direct-test-link.json').write_text(json.dumps(meta,indent=2))
with (e/'new-direct-test-rustc.log').open('w') as log:
    x=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=240)
print('COMPILE_EXIT',x.returncode,flush=True)
if x.returncode:
    print((e/'new-direct-test-rustc.log').read_text()[-4500:],flush=True)
    raise SystemExit(x.returncode)
with (e/'new-direct-test-run.log').open('w') as log:
    x=subprocess.run([str(executable),'--test-threads=1'],stdout=log,stderr=subprocess.STDOUT,timeout=120)
print('RUN_EXIT',x.returncode,flush=True)
print((e/'new-direct-test-run.log').read_text()[-4000:],flush=True)
raise SystemExit(x.returncode)
