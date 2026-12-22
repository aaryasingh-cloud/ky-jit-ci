"""Exact Script completion evidence for synchronous primitive workloads."""
import argparse,collections,concurrent.futures as cf,json,math,os,pathlib,random,struct,sys,tempfile,time
P=pathlib.Path;HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'revision2'))
import sandbox
import runner as r
NODE=P('/mnt/temp/jx-v8-modern-20261126/node-v26.13.1-linux-x64/bin/node')
SM=P('/mnt/temp/jx-benchmark-matrix-20261126/engine-home/.jsvu/bin/sm')
JSC=P('/mnt/temp/jx-benchmark-matrix-20261126/engine-home/.jsvu/bin/jsc')
def num(x):return dict(kind='number',bits=struct.pack('>d',float('nan') if math.isnan(x) else x).hex())
def st(x):return dict(kind='string',utf16=list(struct.unpack('>'+str(len(x.encode('utf-16-be','surrogatepass'))//2)+'H',x.encode('utf-16-be','surrogatepass'))))
def cases():
 fixed=[
 ('integer','var x=3; x*17+2;',num(53),53),
 ('loop','var s=0;for(var i=0;i<100;i++)s+=i;s;',num(4950),4950),
 ('closure','function outer(x){return function(y){return x+y;};}outer(40)(2);',num(42),42),
 ('if-completion','if(true){42;}else{7;}',num(42),42),
 ('try-completion','try{42;}finally{7;}',num(42),42),
 ('negative-zero','-0;',num(-0.),None),
 ('nan','0/0;',num(float('nan')),None),
 ('infinity','1/0;',num(float('inf')),None),
 ('fraction','1.25*4+0.5;',num(5.5),None),
 ('string-ascii','"ab"+"cd";',st('abcd'),None),
 ('lone-surrogate','"\\uD800";',st('\ud800'),None),
 ('surrogate-pair','"\\uD83D"+"\\uDCA9";',st('\U0001f4a9'),None),
 ('undefined','void 0;',dict(kind='undefined'),None),
 ('null','null;',dict(kind='null'),None),
 ('boolean','1===2;',dict(kind='boolean',value=False),None),
 ('signed-zero-observation','Object.is(-0,0);',dict(kind='boolean',value=False),None),
 ('caught-error','try{throw 7;}catch(e){e+35;}',num(42),42),
 ('array-read','var a=[3,5,7,11];a[1]+a[3];',num(16),16)]
 for name,source,want,abi in fixed:yield dict(name=name,source=source,expected=want,expected_raw_i64=abi)
 rng=random.Random(262)
 for i in range(128):
  a,b,c=[rng.randrange(1,100) for _ in range(3)];n=rng.randrange(2,35)
  source=f'var x={a};for(var i=0;i<{n};i++){{if(i%2===0)x+={b};else x-={c};}}x;'
  answer=a+((n+1)//2)*b-(n//2)*c
  yield dict(name=f'loop-branch-{i:03}',source=source,expected=num(answer),expected_raw_i64=answer)
def js_literal(x):return json.dumps(x,ensure_ascii=True)
def shell_probe(src):
 # Indirect eval in an otherwise fresh shell. Independent secondary oracle,
 # explicitly distinguished from Node's exact Script Record.
 return '''(function(){
 var value=(0,eval)('''+js_literal(src)+''');
 var result;
 if(value===undefined) result={kind:"undefined"};
 else if(value===null) result={kind:"null"};
 else if(typeof value==="boolean")result={kind:"boolean",value:value};
 else if(typeof value==="string"){var u=[];for(var i=0;i<value.length;i++)u.push(value.charCodeAt(i));result={kind:"string",utf16:u};}
 else if(typeof value==="number"){var b=new ArrayBuffer(8),d=new DataView(b);d.setFloat64(0,Number.isNaN(value)?NaN:value,false);var s="";for(var j=0;j<8;j++)s+=("0"+d.getUint8(j).toString(16)).slice(-2);result={kind:"number",bits:s};}
 else result={kind:"unsupported_nonprimitive"};
 print(JSON.stringify(result));
 })();'''
def run(c,binary,work,timeout):
 with tempfile.TemporaryDirectory(dir=work) as t:
  wd=P(t);wd.chmod(0o777)
  src=r.write(wd/'source.js',c['source']); driver=r.write(wd/'oracle.cjs',(HERE/'completion-oracle.cjs').read_text());ev=wd/'node.json'
  np=sandbox.proc([NODE,driver,src,ev],wd,timeout)
  node=r.jread(ev) if r.clean(np) and ev.is_file() else {}
  shell=r.write(wd/'secondary.js',shell_probe(c['source']));refs=[]
  for name,p in [('sm',SM),('jsc',JSC)]:
   q=sandbox.proc([p,shell],wd,timeout)
   try:value=json.loads(q['stdout']) if r.clean(q) else None
   except ValueError:value=None
   refs.append(dict(engine=name,value=value,process=q,match=value==c['expected']))
  trusted=node.get('outcome')=='success' and node.get('completion')==c['expected'] and all(x['match'] for x in refs)
  result={}
  for tier in ('vm','compiled_ffi'):
   e=wd/(tier+'.json');q=sandbox.proc([binary,'--tier',tier,'--source',src,'--evidence',e],wd,timeout)
   try:data=r.jread(e) if r.clean(q) and e.is_file() else None
   except (ValueError,OSError):data=None
   status='unverified';reason='missing_or_invalid_evidence'
   if isinstance(data,dict) and data.get('protocol')==1 and data.get('tier')==tier and trusted:
    if data.get('outcome')!='success':reason='tier_refusal_or_error:'+str(data.get('phase'))
    elif data.get('execution_entered') is not True or data.get('execution_completed') is not True:reason='incomplete_execution'
    elif tier=='vm':
     if data.get('frames_remaining')!=0 or data.get('uncaught_present') is not False:reason='unfinished_vm_state'
     elif data.get('completion',{}).get('kind')=='unsupported_nonprimitive':reason='nonprimitive_completion'
     else:status='corroborated_completion' if data.get('completion')==c['expected'] else 'fail';reason='exact_typed_completion_comparison'
    elif c['expected_raw_i64'] is None:reason='raw_abi_not_typed_ecmascript'
    elif data.get('abi')=='raw_sysv_i64':
     status='raw_abi_match' if data.get('raw_i64')==str(c['expected_raw_i64']) else 'raw_abi_mismatch';reason='integer_abi_contract_not_typed_js_completion'
   result[tier]=dict(status=status,reason=reason,evidence=data,process=q)
  return c|dict(source_sha256=r.sha(src),oracle_valid=trusted,node=dict(evidence=node,process=np),secondary=refs,tiers=result)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--binary',type=P,required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--timeout',type=float,default=12);arg=ap.parse_args()
 assert sandbox.available() and 1<=arg.workers<=4
 out=arg.out.resolve();out.mkdir(parents=True,exist_ok=False);work=out/'work';work.mkdir()
 tasks=list(cases());tasks=tasks[:arg.limit] if arg.limit else tasks
 pins={str(p):r.sha(p) for p in [arg.binary,NODE,SM,JSC,HERE/'tier_matrix.py',HERE/'completion-oracle.cjs',P(sandbox.__file__),sandbox.BWRAP]}
 (out/'pins.json').write_text(json.dumps(pins,indent=2));(out/'manifest.json').write_text(json.dumps(tasks,indent=2))
 counts=collections.defaultdict(collections.Counter);seen=set();oracle=0
 def report(done=False):
  d=dict(expected=len(tasks),completed=len(seen),complete=done,oracle_valid=oracle,results={k:dict(v) for k,v in counts.items()})
  p=out/'summary.tmp';p.write_text(json.dumps(d,indent=2));p.replace(out/'summary.json');print(d,flush=True)
 report()
 with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=arg.workers) as pool:
  for fut in cf.as_completed([pool.submit(run,c,arg.binary.resolve(),work,arg.timeout) for c in tasks]):
   x=fut.result();assert x['name'] not in seen;seen.add(x['name']);oracle+=x['oracle_valid']
   for tier,q in x['tiers'].items():counts[tier][q['status']]+=1
   f.write(json.dumps(x)+'\n')
   if len(seen)%10==0:report()
  f.flush();os.fsync(f.fileno())
 assert len(seen)==len(tasks) and all(r.sha(P(p))==h for p,h in pins.items())
 report(True)
if __name__=='__main__':main()
