"""Typed scalar completion gate, never treating raw ABI equality as a JS pass."""
import argparse,collections,concurrent.futures as cf,json,math,os,pathlib,struct,sys,time
P=pathlib.Path;HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'revision3'))
import tier_matrix as t
r=t.r;sandbox=t.sandbox
def decoded(ev):
    if not isinstance(ev,dict) or ev.get('audit_revision')!=2 or ev.get('protocol')!=1 or ev.get('tier')!='compiled_ffi':
        return None
    if ev.get('outcome')!='success' or ev.get('execution_entered') is not True or ev.get('execution_completed') is not True or ev.get('abi')!='raw_sysv_i64':
        return None
    try:
        raw=int(ev['raw_i64'])
        if not -(1<<63)<=raw<(1<<63) or ev['raw_i64']!=str(raw) or ev['raw_bits']!=f'{raw & ((1<<64)-1):016x}':return None
    except (ValueError,KeyError,TypeError):return None
    proof=ev.get('representation_proof')
    k=next(iter(proof)) if isinstance(proof,dict) and len(proof)==1 else proof if isinstance(proof,str) else None
    if k=='I32' and -(1<<31)<=raw<(1<<31):value=t.num(raw)
    elif k=='U32' and 0<=raw<(1<<32):value=t.num(raw)
    elif k=='I64' and abs(raw)<=1<<53:value=t.num(raw)
    elif k in ('F64','OrderedF64','NonNaNNonNegZeroF64'):
        f=struct.unpack('>d',bytes.fromhex(ev['raw_bits']))[0]
        if k=='OrderedF64' and math.isnan(f):return None
        if k=='NonNaNNonNegZeroF64' and (math.isnan(f) or (f==0 and math.copysign(1,f)<0)):return None
        value=t.num(f)
    elif k=='Bool' and raw in (0,1):value=dict(kind='boolean',value=bool(raw))
    elif k=='Undefined' and raw==1:value=dict(kind='undefined')
    elif k=='Null' and raw==0:value=dict(kind='null')
    else:return None
    return value if value==ev.get('completion') else None
def decide(x):
    lane=x['tiers']['compiled_ffi'];ev=lane.get('evidence')
    if not x['oracle_valid']:return dict(status='unverified',reason='oracle_disagreement')
    if not r.clean(lane['process']):return dict(status='unverified',reason='process_failure')
    val=decoded(ev)
    if val is None:return dict(status='unverified',reason='no_consistent_scalar_representation_proof')
    return dict(status='corroborated_completion' if val==x['expected'] else 'fail',reason='typed_completion_compared',actual=val)
def controls():
    base=dict(protocol=1,audit_revision=2,tier='compiled_ffi',phase='runtime',outcome='success',execution_entered=True,execution_completed=True,abi='raw_sysv_i64',raw_i64='1',raw_bits='0000000000000001')
    assert decoded(base|dict(representation_proof={'I32':{'range':None}},completion=t.num(1)))==t.num(1)
    assert decoded(base|dict(representation_proof='Undefined',completion=dict(kind='undefined')))==dict(kind='undefined')
    assert decoded(base|dict(representation_proof='Bool',completion=dict(kind='boolean',value=True)))==dict(kind='boolean',value=True)
    assert decoded(base|dict(representation_proof=None,completion=t.num(1))) is None
    assert decoded(base|dict(representation_proof='Undefined',completion=t.num(1))) is None
    assert decoded(base|dict(representation_proof='Bool',raw_i64='2',raw_bits='0000000000000002',completion=dict(kind='boolean',value=True))) is None
    assert decoded(base|dict(representation_proof='Null',completion=dict(kind='null'))) is None
    assert decoded(base|dict(representation_proof='Bool',raw_bits='0000000000000000',completion=dict(kind='boolean',value=True))) is None
    assert decoded(base|dict(representation_proof='Bool',execution_completed=False,completion=dict(kind='boolean',value=True))) is None
    assert decoded(base|dict(representation_proof='Latin1String',completion=dict(kind='string',utf16=[65]))) is None
    assert decoded(base|dict(representation_proof='F64',raw_i64='-9223372036854775808',raw_bits='8000000000000000',completion=t.num(-0.)))==t.num(-0.)
    print('11 typed-evidence controls passed',flush=True)
def cases():
    yield from t.cases()
    import tier_probes
    for name,body,want in tier_probes.CASES:
        yield dict(name='original-'+name,source=body+'\nanswer;',expected=t.num(want),expected_raw_i64=want if isinstance(want,int) else None)
    for name,src,expected in [
      ('true-vs-one','true;',dict(kind='boolean',value=True)),
      ('int-one','1;',t.num(1)),
      ('int-zero','0;',t.num(0)),
      ('empty-script',';',dict(kind='undefined')),
      ('tail-declaration','42;var x=9;',t.num(42)),
      ('tail-block','42;{let x=9;}',t.num(42)),
      ('tail-conditional-declaration','42;var y=true?2:3;',t.num(42)),
      ('callee-float','function f(){return 5.5;} f();',t.num(5.5)),
      ('callee-bool','function f(){return true;} f();',dict(kind='boolean',value=True)),
      ('minus-zero-float','-0.0;',t.num(-0.)),
      ('negative-mul-zero','0 * -3;',t.num(-0.)),
      ('negative-rem-zero','-6 % 3;',t.num(-0.)),
      ('explicit-undefined','42;void 0;',dict(kind='undefined')),
      ('compound-empty-if','42;if(false){7;}',dict(kind='undefined')),
      ('compound-block','{42;var x=9;}',t.num(42)),
      ('compound-loop','for(var i=0;i<3;i++){i;}',t.num(2)),
      ('undefined-vs-one','function f(){} f();',dict(kind='undefined')),
      ('u32','(-1) >>> 0;',t.num(4294967295)),
    ]:yield dict(name=name,source=src,expected=expected,expected_raw_i64=None)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--binary',type=P);ap.add_argument('--out',type=P);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--controls-only',action='store_true');a=ap.parse_args()
    controls()
    if a.controls_only:return
    assert a.binary and a.out and sandbox.available() and 1<=a.workers<=4
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);work=out/'work';work.mkdir()
    tasks=list(cases());names={x['name'] for x in tasks};assert len(names)==len(tasks)
    pins={str(p):r.sha(p) for p in [a.binary,t.NODE,t.SM,t.JSC,P(t.__file__),t.HERE/'completion-oracle.cjs',P(sandbox.__file__),sandbox.BWRAP,HERE/'typed_matrix.py']}
    (out/'pins.json').write_text(json.dumps(pins,indent=2));(out/'manifest.json').write_text(json.dumps(tasks,indent=2))
    seen=set();counts=collections.defaultdict(collections.Counter);oracle=0
    def summary(complete=False):
        data=dict(expected=len(tasks),completed=len(seen),complete=complete,oracle_valid=oracle,results={k:dict(v) for k,v in counts.items()})
        p=out/'summary.tmp';p.write_text(json.dumps(data,indent=2));p.replace(out/'summary.json');print(data,flush=True)
    summary()
    with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for fut in cf.as_completed([pool.submit(t.run,c,a.binary.resolve(),work,20) for c in tasks]):
            x=fut.result();assert x['name'] in names and x['name'] not in seen;seen.add(x['name']);oracle+=x['oracle_valid']
            x['typed_compiled']=decide(x)
            counts['compiled_typed'][x['typed_compiled']['status']]+=1
            counts['vm'][x['tiers']['vm']['status']]+=1
            f.write(json.dumps(x)+'\n')
            if len(seen)%10==0:summary()
        f.flush();os.fsync(f.fileno())
    assert seen==names and all(r.sha(P(p))==h for p,h in pins.items())
    summary(True)
if __name__=='__main__':main()
