import os,sys,subprocess,pathlib,hashlib,json
e=pathlib.Path(__file__).resolve().parent
root=e.parents[2]
old=e.parent/'round51-native-fields'
snap=pathlib.Path('/mnt/sharedata/worktrack/agent1-round56-20261129/source')
build=pathlib.Path('/mnt/sharedata/cargo-target/debug/build')
rustc='/root/.cargo/bin/rustc'
env=dict(os.environ,RUSTC_BOOTSTRAP='1',PATH='/root/.cargo/bin:'+os.environ.get('PATH',''))
deps=[p for p in build.glob('*/*/out') if any(p.glob('*.rlib')) or any(p.glob('*.so'))]
externs={}
for n in ('serde','num_bigint','num_traits','ryu_js'):
 candidates=sorted(build.glob('*/**/lib'+n+'-*.rlib'))
 if n=='num_bigint': candidates=[p for p in candidates if '1debf0ccb604f721' in str(p)]
 assert len(candidates)==1,(n,candidates)
 externs[n]=candidates[0]
base=[rustc,'--edition=2021','-O']
for p in deps: base+=['-L','dependency='+str(p)]
for n,p in externs.items():base+=['--extern',n+'='+str(p)]
results={}
for source,label in [('native-direct-harness.rs','direct'),('native-stress-128-seeds.rs','stress128')]:
 p=e/('round56-'+source)
 text=(old/source).read_text().replace('/root/extraction/dataset/data/ky-jit/ir/src/',str(snap/'src')+'/'); text=text.replace('mod runtime {', 'mod runtime {\n    #[path="'+str(snap/'src/runtime/symbol.rs')+'"] pub mod symbol;', 1); p.write_text(text)
 for asan in [False,True]:
  key=label+('-asan' if asan else '-optimized')
  exe=e/('round56-native-'+key)
  cmd=base+(['-g','-Zsanitizer=address'] if asan else [])+[str(p),'-o',str(exe)]
  with (e/(key+'-build.log')).open('w') as f:r=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180)
  print('BUILD',key,r.returncode,flush=True)
  if r.returncode: print((e/(key+'-build.log')).read_text()[-3000:]);sys.exit(r.returncode)
  with (e/(key+'-run.log')).open('w') as f:r=subprocess.run([str(exe)],env=dict(env,ASAN_OPTIONS='detect_leaks=1:halt_on_error=1'),stdout=f,stderr=subprocess.STDOUT,timeout=180)
  t=(e/(key+'-run.log')).read_text()
  expected=(old/('native-direct-results.log' if label=='direct' else 'native-stress-128-seeds.log')).read_text().splitlines()
  expected=[x for x in expected if x.isupper() and (x.endswith('_PASS') or '_PASS' in x or 'REJECTED' in x)]
  missing=[x for x in expected if x not in t]
  results[key]={'exit':r.returncode,'sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'expected_markers':len(expected),'missing_markers':missing,'asan_leak_detection':asan}
  print('RUN',key,results[key],flush=True)
  if r.returncode or missing: print(t[-4500:]);sys.exit(2)
(e/'native-regression-gate.json').write_text(json.dumps(results,indent=2)+'\n')
