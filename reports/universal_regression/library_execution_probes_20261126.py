import sys,pathlib,json,tempfile,hashlib,concurrent.futures as cf
P=pathlib.Path
sys.path.insert(0,'/mnt/temp/jx-universal-matrix-20261126/revision7-snapshot/revision2')
import sandbox
B=sandbox.BENCH; E=sandbox.EXT
bin=P(sys.argv[1]);out=P(sys.argv[2]);out.mkdir()
cases=[
('lodash',E/'lodash/dist/lodash.js',"""print(JSON.stringify([_.map([1,2,3],function(x){return x*x}),_.get({a:[{b:9}]},'a[0].b'),_.uniq([1,1,2,3]),_.groupBy([1,2,3,4],function(x){return x%2}),_.isEqual({x:[1,2]},{x:[1,2]})]));"""),
('lodash-min',E/'lodash/dist/lodash.min.js',"""print(JSON.stringify([_.map([1,2,3],function(x){return x*x}),_.get({a:[{b:9}]},'a[0].b'),_.uniq([1,1,2,3])]));"""),
('acorn',B/'tools/node_modules/acorn/dist/acorn.js',"""var a=acorn.parse('const f = (x) => x ** 2;', {ecmaVersion:'latest'}); print(JSON.stringify([a.type,a.body[0].type,a.body[0].declarations[0].init.type,a.body[0].declarations[0].init.body.operator]));"""),
('rxjs',B/'tools/node_modules/rxjs/dist/bundles/rxjs.umd.js',"""var seen=[];rxjs.of(1,2,3).pipe(rxjs.map(function(x){return x*3}),rxjs.filter(function(x){return x>3})).subscribe({next:function(x){seen.push(x)},complete:function(){print(JSON.stringify(seen))}});"""),
('rxjs-min',B/'tools/node_modules/rxjs/dist/bundles/rxjs.umd.min.js',"""var seen=[];rxjs.of(1,2,3).pipe(rxjs.map(function(x){return x*3})).subscribe({next:function(x){seen.push(x)},complete:function(){print(JSON.stringify(seen))}});"""),
('typescript',E/'typescript-distribution/package/lib/typescript.js',"""var r=ts.transpileModule('const n: number = 3;', {compilerOptions:{target:ts.ScriptTarget.ES2020}});print(JSON.stringify([r.outputText.trim(),r.diagnostics.length]));"""),
]
def run(c):
 name,path,probe=c
 with tempfile.TemporaryDirectory(dir=out) as td:
  w=P(td);w.chmod(0o777)
  f=w/'probe.js';f.write_bytes(path.read_bytes()+b'\n;\n'+probe.encode());f.chmod(0o644)
  # d8 uses a Script goal and real print, no CommonJS injection.
  n=sandbox.proc([B/'engine-home/.jsvu/bin/v8',f],w,20)
  ev=w/'jx.json';j=sandbox.proc([bin,'--source',f,'--evidence',ev],w,25)
  e=json.loads(ev.read_text()) if ev.exists() else {}
  ok=n['code']==0 and not n['timeout'] and bool(n['stdout'].strip()) and j['code']==0 and e.get('outcome')=='success' and e.get('evaluation_completed') and j['stdout']==n['stdout']
  row=dict(name=name,source=str(path),source_sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),probe=probe,status='pass' if ok else 'reference_failed' if n['code']!=0 or n['timeout'] else 'jx_timeout' if j['timeout'] else 'jx_mismatch',reference=n,jx=j,evidence=e)
  (out/(name+'.json')).write_text(json.dumps(row,indent=2));print(name,row['status'],repr(n['stdout'][:200]),e.get('diagnostic'),flush=True)
  return row
with cf.ThreadPoolExecutor(max_workers=2) as pool: rows=list(pool.map(run,cases))
(out/'summary.json').write_text(json.dumps([dict(name=r['name'],status=r['status'],diagnostic=r['evidence'].get('diagnostic'),reference_stdout=r['reference']['stdout'],jx_stdout=r['jx']['stdout']) for r in rows],indent=2))
