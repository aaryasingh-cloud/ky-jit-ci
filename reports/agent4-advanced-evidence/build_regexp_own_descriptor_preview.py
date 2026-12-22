#!/usr/bin/env python3
"""Isolated direct-rustc verification build, using existing Cargo dependencies."""
import hashlib,json,os,pathlib,subprocess
out=pathlib.Path('/mnt/sharedata/cargo-target/agent4-regexp-own-descriptor-preview')
snap=out/'snapshot'
repo=pathlib.Path('/root/extraction/dataset/data/ky-jit/ir')
raw=json.loads((out/'metadata-command.json').read_text())
flags=[];externs=[];search=[]
for i,x in enumerate(raw[:-1]):
 if x in ('--cfg','--check-cfg'): flags.extend([x,raw[i+1]])
 elif x=='--extern': externs.extend([x,raw[i+1]])
 elif x=='-L': search.extend([x,raw[i+1]])
for d in sorted(pathlib.Path('/mnt/sharedata/cargo-target/debug/build').glob('*/*/out')):
 if any(d.glob('*.rlib')) or any(d.glob('*.so')):search.extend(['-L','dependency='+str(d)])
env=os.environ.copy()
env.update(CARGO_MANIFEST_DIR=str(repo),CARGO_PKG_VERSION='0.1.0')
# Explicitly bound compiler concurrency; no shared incremental cache or Cargo lock.
opts=['-C','opt-level=0','-C','debuginfo=0','-C','codegen-units=8']
link=['-L','native=/usr/lib/llvm-21/lib','-l','dylib=LLVM-21','-C','link-arg=-Wl,-rpath,/usr/lib/llvm-21/lib']
def run(name,cmd):
 print(name,flush=True)
 (out/(name+'-command.json')).write_text(json.dumps(cmd))
 with (out/(name+'.log')).open('w') as f:
  r=subprocess.run(['nice','-n','15']+cmd,cwd=snap,env=env,stdout=f,stderr=subprocess.STDOUT)
 print(name,'exit',r.returncode,flush=True)
 if r.returncode: print((out/(name+'.log')).read_text()[-5000:],flush=True);raise SystemExit(r.returncode)
lib=out/'libjx_ir_preview.rlib'
exe=out/'jx-preview'
manifest={str(p.relative_to(snap)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((snap/'src').rglob('*')) if p.is_file()}
(out/'snapshot-source-sha256.json').write_text(json.dumps(manifest))
if not lib.exists():run('preview-codegen',[raw[0],'--crate-name','jx_ir','--edition=2021',str(snap/'src/lib.rs'),'--crate-type','rlib','--emit=link','-o',str(lib)]+flags+opts+externs+search+link)
run('preview-link',[raw[0],'--crate-name','jx','--edition=2021',str(snap/'src/bin/jx.rs'),'--crate-type','bin','-o',str(exe),'--extern',f'jx_ir={lib}']+flags+opts+externs+search+link)
assert all(hashlib.sha256((snap/p).read_bytes()).hexdigest()==h for p,h in manifest.items())
print('binary_sha256',hashlib.sha256(exe.read_bytes()).hexdigest(),flush=True)
