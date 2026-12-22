import sys,pathlib,json,tempfile,hashlib,collections
P=pathlib.Path
sys.path.insert(0,'/mnt/temp/jx-universal-matrix-20261126/revision7-snapshot/revision2')
import sandbox
B=sandbox.BENCH;src=B/'suites/octane';native=P(sys.argv[1]);cli=P(sys.argv[2]);out=P(sys.argv[3]);out.mkdir()
# Original run.js file groups, retaining dependency order. No score claims:
# run each registered workload with its original setup/teardown and checksum.
groups=[['richards'],['deltablue'],['crypto'],['raytrace'],['earley-boyer'],['regexp'],['splay'],['navier-stokes'],['pdfjs'],['mandreel'],['gbemu-part1','gbemu-part2'],['code-load'],['box2d'],['zlib','zlib-data'],['typescript','typescript-input','typescript-compiler']]
driver="""
BenchmarkSuite.ResetRNG();
for(var jxSuiteIndex=0;jxSuiteIndex<BenchmarkSuite.suites.length;jxSuiteIndex++){
  var jxSuite=BenchmarkSuite.suites[jxSuiteIndex];
  for(var jxBenchIndex=0;jxBenchIndex<jxSuite.benchmarks.length;jxBenchIndex++){
    var jxBench=jxSuite.benchmarks[jxBenchIndex];
    jxBench.Setup();
    var jxIterations=jxBench.name==='NavierStokes'?15:1;
    for(var jxIter=0;jxIter<jxIterations;jxIter++)jxBench.run();
    jxBench.TearDown();
    print("JX_WORKLOAD_COMPLETED:"+jxBench.name);
  }
}
"""
rows=[]
for group in groups:
 name=group[0];files=[src/'base.js']+[src/(g+'.js') for g in group]
 with tempfile.TemporaryDirectory(dir=out) as td:
  w=P(td);w.chmod(0o777);f=w/'workload.js';f.write_bytes(b'\n;\n'.join(p.read_bytes() for p in files)+b'\n;\n'+driver.encode())
  v=sandbox.proc([B/'engine-home/.jsvu/bin/v8',f],w,25)
  q=sandbox.proc([native,'--source',f,'--evidence',w/'audit.json'],w,40)
  e=json.loads((w/'audit.json').read_text()) if (w/'audit.json').exists() else {}
  c=sandbox.proc([cli,f],w,40,{'JX_TRACE_TIER':'1'})
  markers=[x for x in v['stdout'].splitlines() if x.startswith('JX_WORKLOAD_COMPLETED:')]
  vok=v['code']==0 and not v['timeout'] and bool(markers)
  refok=vok and q['code']==0 and not q['timeout'] and e.get('outcome')=='success' and e.get('evaluation_completed') and q['stdout']==v['stdout']
  cliok=vok and c['code']==0 and not c['timeout'] and c['stdout']==v['stdout']
  row=dict(name=name,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},v8=v,native=q,cli=c,evidence=e,markers=markers,reference_status='pass' if refok else 'reference_failed' if not vok else 'timeout' if q['timeout'] else 'fail',cli_status='pass' if cliok else 'reference_failed' if not vok else 'timeout' if c['timeout'] else 'fail')
  rows.append(row);(out/(name+'.json')).write_text(json.dumps(row,indent=2));print(name,row['reference_status'],row['cli_status'],e.get('diagnostic'),c['stderr'][-180:],flush=True)
  (out/'summary.json').write_text(json.dumps(dict(expected=len(groups),completed=len(rows),complete=len(rows)==len(groups),reference_counts=dict(collections.Counter(x['reference_status'] for x in rows)),cli_counts=dict(collections.Counter(x['cli_status'] for x in rows)),rows=[dict(name=x['name'],reference_status=x['reference_status'],cli_status=x['cli_status'],diagnostic=x['evidence'].get('diagnostic'),cli_stderr=x['cli']['stderr'][-300:]) for x in rows]),indent=2))
