"""Execute the downloaded Acorn test fixtures through the real upstream driver and Acorn 8.19 distribution."""
import sys,pathlib,json,tempfile,hashlib,re,collections,concurrent.futures as cf
P=pathlib.Path
sys.path.insert(0,'/mnt/temp/jx-universal-matrix-20261126/revision7-snapshot/revision2')
import sandbox
B=sandbox.BENCH;E=sandbox.EXT/'acorn/test';dist=B/'tools/node_modules/acorn/dist/acorn.js';native=P(sys.argv[1]);out=P(sys.argv[2]);out.mkdir()
names=re.findall(r'require\("(\./tests[^"]+)"\)',(E/'run.js').read_text())
assert len(names)==len(set(names))
def make(f):
 return ("""var modules = Object.create(null);
function require(id) { if(!Object.prototype.hasOwnProperty.call(modules,id)) throw Error("unsupported host module "+id);return modules[id]; }
function register(id, factory){var module={exports:{}};factory(module,module.exports,require);modules[id]=module.exports;}
register("../acorn",function(module,exports,require){\n"""+dist.read_text()+"\n});\nregister('./driver.js',function(module,exports,require){\n"+(E/'driver.js').read_text()+"\n});\nregister("+json.dumps(f)+",function(module,exports,require){\n"+(E/f).read_text()+"""
});
var stats={tests:0,failures:[]};
require('./driver.js').runTests({parse:require('../acorn').parse}, function(state,code,message){
  stats.tests++;if(state!=='ok')stats.failures.push([state,code,message]);
});
print("JX_ACORN_RESULT:"+JSON.stringify(stats));
""")
def parse(q):
 lines=[x for x in q['stdout'].splitlines() if x.startswith('JX_ACORN_RESULT:')]
 if q['code']==0 and not q['timeout'] and len(lines)==1:
  try:return json.loads(lines[0].split(':',1)[1])
  except ValueError:pass
 return None
def run(name):
 p=E/name;src=p.read_text()
 if re.search(r'require\(["\']fs["\']\)',src):return dict(name=name,status='host_dependency',source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 with tempfile.TemporaryDirectory(dir=out) as td:
  w=P(td);w.chmod(0o777);f=w/'test.js';f.write_text(make(name));v=sandbox.proc([B/'engine-home/.jsvu/bin/v8',f],w,25);q=sandbox.proc([native,'--source',f,'--evidence',w/'evidence.json'],w,45)
  e=json.loads((w/'evidence.json').read_text()) if (w/'evidence.json').exists() else {}
  a=parse(v);b=parse(q);ok=a is not None and b is not None and b==a and e.get('outcome')=='success' and e.get('evaluation_completed')
  return dict(name=name,status='pass' if ok else 'reference_failed' if a is None else 'timeout' if q['timeout'] else 'fail',reference=a,jx=b,evidence=e,reference_process=v,jx_process=q,source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
rows=[]
with cf.ThreadPoolExecutor(max_workers=2) as pool:
 for future in cf.as_completed([pool.submit(run,n) for n in names]):
  x=future.result();rows.append(x);(out/(P(x['name']).name+'.json')).write_text(json.dumps(x,indent=2));print(x['name'],x['status'],(x.get('reference') or {}).get('tests'),(x.get('jx') or {}).get('tests'),(x.get('evidence') or {}).get('diagnostic'),flush=True)
  summary=dict(expected=len(names),completed=len(rows),complete=len(names)==len(rows),counts=dict(collections.Counter(x['status'] for x in rows)),reference_cases=sum((x.get('reference') or {}).get('tests',0) for x in rows),jx_completed_cases=sum((x.get('jx') or {}).get('tests',0) for x in rows),rows=[dict(name=x['name'],status=x['status'],reference_cases=(x.get('reference') or {}).get('tests'),jx_cases=(x.get('jx') or {}).get('tests'),jx_failures=len((x.get('jx') or {}).get('failures',[])),diagnostic=(x.get('evidence') or {}).get('diagnostic')) for x in rows])
  (out/'summary.json').write_text(json.dumps(summary,indent=2))
