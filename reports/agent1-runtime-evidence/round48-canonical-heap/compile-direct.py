from pathlib import Path
import sys,subprocess
target=Path('/mnt/sharedata/cargo-target/debug/build')
args=['/root/.cargo/bin/rustc','--edition=2021',sys.argv[1],'-o',sys.argv[2],'-Awarnings',*sys.argv[3:]]
for p in target.glob('*/*/out'):
    args.extend(['-L','dependency='+str(p)])
for name,pattern in [('serde','serde/*/out/libserde-*.rlib'),('num_traits','num-traits/*/out/libnum_traits-*.rlib'),('num_bigint','num-bigint/1debf0ccb604f721/out/libnum_bigint-*.rlib'),('ryu_js','ryu-js/*/out/libryu_js-*.rlib')]:
    choices=list(target.glob(pattern))
    if not choices: raise RuntimeError(name)
    args.extend(['--extern',name+'='+str(choices[0])])
subprocess.run(args,check=True)
