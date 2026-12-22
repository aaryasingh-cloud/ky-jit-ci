import sys,pathlib,json,tempfile,hashlib,concurrent.futures as cf
P=pathlib.Path
sys.path.insert(0,'/mnt/temp/jx-universal-matrix-20261126/revision7-snapshot/revision2')
import sandbox
B=sandbox.BENCH; src=B/'suites/octane';bin=P(sys.argv[1]);out=P(sys.argv[2]);out.mkdir()
cases=[('richards','runRichards();'),('deltablue','deltaBlue();'),('raytrace','renderScene();'),('navier-stokes','setupNavierStokes();for(var frame=0;frame<15;frame++)runNavierStokes();tearDownNavierStokes();'),('splay','SplaySetup();SplayRun();SplayTearDown();')]
def run(c):
 name,code=c
 with tempfile.TemporaryDirectory(dir=out) as td:
  w=P(td);w.chmod(0o777);f=w/'run.js';f.write_bytes((src/'base.js').read_bytes()+b'\n;\n'+(src/(name+'.js')).read_bytes()+b'\n;\n'+code.encode()+b'\nprint("JX_BENCH_CORRECTNESS_OK");\n')
  n=sandbox.proc([B/'engine-home/.jsvu/bin/v8',f],w,25)
  ev=w/'jx.json';j=sandbox.proc([bin,'--source',f,'--evidence',ev],w,35)
  e=json.loads(ev.read_text()) if ev.exists() else {}
  ok=n['code']==0 and not n['timeout'] and 'JX_BENCH_CORRECTNESS_OK' in n['stdout'] and j['code']==0 and not j['timeout'] and e.get('outcome')=='success' and e.get('evaluation_completed') and j['stdout']==n['stdout']
  status='pass' if ok else 'reference_failed' if n['code']!=0 or n['timeout'] else 'jx_timeout' if j['timeout'] else 'jx_mismatch'
  row=dict(name=name,status=status,source_sha256=hashlib.sha256((src/(name+'.js')).read_bytes()).hexdigest(),driver=code,reference=n,jx=j,evidence=e)
  (out/(name+'.json')).write_text(json.dumps(row,indent=2));print(name,status,n['ms'],j['ms'],e.get('diagnostic'),flush=True)
  return row
with cf.ThreadPoolExecutor(max_workers=1) as pool: rows=list(pool.map(run,cases))
(out/'summary.json').write_text(json.dumps([dict(name=r['name'],status=r['status'],diagnostic=r['evidence'].get('diagnostic'),reference_ms=r['reference']['ms'],jx_ms=r['jx']['ms']) for r in rows],indent=2))
