import os,pathlib,subprocess,hashlib,json,statistics,re
e=pathlib.Path(__file__).resolve().parent
old=e.parent/'round51-native-fields'/'native-direct-harness.rs'
prefix=old.read_text().split('use runtime::heap::{Heap, ArrayKind, NativeField};',1)[0]
before=pathlib.Path('/mnt/sharedata/cargo-target/agent1-round55-20261129/source')
after=pathlib.Path('/mnt/sharedata/worktrack/agent1-round56-20261129/source-v2')
build=pathlib.Path('/mnt/sharedata/cargo-target/debug/build')
env=dict(os.environ,RUSTC_BOOTSTRAP='1',PATH='/root/.cargo/bin:'+os.environ.get('PATH',''))
base=['/root/.cargo/bin/rustc','--edition=2021','-O','-Zprint-type-sizes']
for p in build.glob('*/*/out'):
 if any(p.glob('*.rlib')) or any(p.glob('*.so')):base+=['-L','dependency='+str(p)]
for n in ('serde','num_bigint','num_traits','ryu_js'):
 candidates=sorted(build.glob('*/**/lib'+n+'-*.rlib'))
 if n=='num_bigint':candidates=[p for p in candidates if '1debf0ccb604f721' in str(p)]
 assert len(candidates)==1,(n,candidates)
 base+=['--extern',n+'='+str(candidates[0])]
body=r'''
use runtime::value::{Heap,HeapObject,Value,ObjectRef,CanonicalRoot};
use runtime::object::set_proto_link;
use ir::types::{Type,ElemKind};
use std::time::Instant;
fn shape(h:&mut Heap)->u32 {h.create_shape("Object".into(), vec!["child".into()],vec![Type::JxValue],0,ElemKind::PackedObject)}
fn force_native(h:&mut Heap){
    let native=h.native_physical_heap_mut().expect("physical owner");
    native.collect_nursery();
    native.gc_mut().collect_old_gen();
}
fn graph(){
    let mut h=Heap::new();let s=shape(&mut h);
    for _ in 0..300 {h.allocate(s,0);}
    let parent=h.allocate(s,1);
    let child=h.allocate(s,1);
    let proto=h.allocate(s,1);
    let legacy_s=h.create_shape("Legacy".into(),vec![],vec![],0,ElemKind::PackedObject);
    let legacy=h.allocate(legacy_s,1);
    h.get_mut(parent).fields[0]=Value::Object(child);
    h.get_mut(child).fields[0]=Value::Object(legacy);
    h.get_mut(legacy).fields[0]=Value::BuiltinMethod {receiver:Box::new(Value::Object(parent)),method:"cycle".into()};
    h.get_mut(proto).fields[0]=Value::Int(42);
    set_proto_link(h.get_mut(parent),Some(proto));
    let native_alias=h.pin_physical_root(parent).unwrap();
    #[cfg(round56)]
    let root=h.pin_canonical_from_physical_root(native_alias).unwrap();
    #[cfg(not(round56))]
    let root=h.pin_root(parent).unwrap();
    assert!(h.native_physical_heap_mut().unwrap().release_native_handle(native_alias));
    #[cfg(round56)] assert!(h.pin_canonical_from_physical_root(native_alias).is_none());
    let live=h.mark_reachable(&[]);
    for r in [parent,child,legacy,proto]{assert!(live[r.0]);}
    assert_eq!(live.iter().filter(|&&b| b).count(),4);
    force_native(&mut h);
    // Mutate a real dynamic field, collect during a scoped callback, then
    // return abruptly. CanonicalRoot remains the sole durable root receipt.
    fn callback(h:&mut Heap,root:CanonicalRoot,s:u32)->Result<(), &'static str>{
        let parent=h.resolve_root(root).unwrap();
        let replacement=h.allocate(s,1);
        let original=h.get(parent).fields[0].clone();
        h.get_mut(replacement).fields[0]=original;
        h.get_mut(parent).fields[0]=Value::Object(replacement);
        force_native(h);Err("callback abrupt")
    }
    assert_eq!(callback(&mut h,root,s),Err("callback abrupt"));
    let live=h.mark_reachable(&[]);assert_eq!(live.iter().filter(|&&b| b).count(),5);
    let (mut fresh,remap)=h.compact_live(&live,&[]).unwrap();
    drop(h);
    let current=fresh.resolve_root(root).unwrap();
    assert_eq!(current,ObjectRef(remap[parent.0]));
    let replacement=fresh.get(current).fields[0].as_object().unwrap();
    let current_child=fresh.get(replacement).fields[0].as_object().unwrap();
    let current_legacy=fresh.get(current_child).fields[0].as_object().unwrap();
    assert_eq!(fresh.get(current_legacy).fields[0],Value::BuiltinMethod{receiver:Box::new(Value::Object(current)),method:"cycle".into()});
    let alias=fresh.pin_physical_from_canonical_root(root).unwrap();
    #[cfg(round56)] {let restored=fresh.pin_canonical_from_physical_root(alias).unwrap();assert_eq!(fresh.same_root_object(root,restored),Some(true));assert!(fresh.release_root(restored));}
    assert!(fresh.native_physical_heap_mut().unwrap().release_native_handle(alias));
    assert!(fresh.release_root(root));
    println!("DYNAMIC_GRAPH_SEMANTIC_TRACE_NATIVE_RELOCATION_AND_ABRUPT_CALLBACK_PASS");
}
fn bench(){
    let mut h=Heap::new();let s=shape(&mut h);
    let anchor=h.allocate(s,1);
    h.get_mut(anchor).fields[0]=Value::Int(42);
    let root=h.pin_root(anchor).unwrap();
    let start=Instant::now();let mut checksum=0usize;let mut compact=0;
    for i in 0..500000 {
        let obj=h.allocate_fields(s,vec![Value::Int(i)]);
        assert_eq!(h.get(obj).fields[0],Value::Int(i));
        checksum+=((i&1) as usize);
        if h.collection_due(){
            let live=h.mark_reachable(&[]);
            let (fresh,_)=h.compact_live(&live,&[]).unwrap();
            h=fresh;h.reset_collection_budget();compact+=1;
            assert_eq!(h.get(h.resolve_root(root).unwrap()).fields[0],Value::Int(42));
        }
    }
    assert_eq!(checksum,250000);
    let elapsed=start.elapsed().as_secs_f64()*1000.0;
    let n=h.native_physical_heap().unwrap();let stats=n.gc().stats();
    let field_bytes:usize=(0..h.object_count()).map(|i|h.get(ObjectRef(i)).fields.capacity()*std::mem::size_of::<Value>()).sum();
    println!("ALLOCATION_WORKLOAD_PASS allocations=500000 checksum={} compact={} ms={:.3} current_objects={} physical_objects={} field_capacity_bytes={} native_used_bytes={} native_allocated_bytes={} native_collections={} physical_root_count={} record_bytes={} value_bytes={}",checksum,compact,elapsed,h.object_count(),h.physically_owned_ordinary_count(),field_bytes,stats.nursery_used+stats.old_gen_used,stats.bytes_allocated,stats.collections,n.gc().gather_roots().len(),std::mem::size_of::<HeapObject>(),std::mem::size_of::<Value>());
}
fn main(){if std::env::args().nth(1).as_deref()==Some("bench"){bench()}else{graph()}}
'''
binaries={}
for name,snap in [('before',before),('after',after)]:
 text=prefix.replace('/root/extraction/dataset/data/ky-jit/ir/src/',str(snap/'src')+'/')
 text=text.replace('mod runtime {','mod runtime {\n    #[path="'+str(snap/'src/runtime/symbol.rs')+'"] pub mod symbol;',1)
 # Before source may not refer to symbol yet; using its real module is harmless.
 src=e/('semantic-heap-'+name+'.rs');src.write_text(text+body)
 exe=e/('semantic-heap-'+name);binaries[name]=exe
 cmd=base+(['--cfg','round56'] if name=='after' else [])+[str(src),'-o',str(exe)]
 with (e/('semantic-heap-'+name+'-build.log')).open('w') as f:r=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=120)
 if r.returncode:print((e/('semantic-heap-'+name+'-build.log')).read_text()[-4500:]);raise SystemExit(r.returncode)
 r=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
 print('GRAPH',name,r.returncode,r.stdout.strip(),r.stderr[-300:],flush=True)
 assert r.returncode==0
 (e/('semantic-heap-'+name+'-graph.log')).write_text(r.stdout+r.stderr)
rows=[]
for trial in range(4):
 for name in (['before','after'] if trial%2==0 else ['after','before']):
  r=subprocess.run(['/usr/bin/time','-f','RSS_KB=%M',str(binaries[name]),'bench'],capture_output=True,text=True,timeout=120)
  assert r.returncode==0,(name,r.stdout,r.stderr)
  m=re.search(r'ms=([0-9.]+)',r.stdout); rss=re.search(r'RSS_KB=(\d+)',r.stderr)
  assert m and rss
  rows.append(dict(name=name,trial=trial,ms=float(m[1]),rss_kb=int(rss[1]),details=r.stdout.strip()))
  print(name,trial,m[1],rss[1],r.stdout.strip(),flush=True)
result={'scope':'matched rustc -O direct production runtime::value::Heap workload; stub IR type module; no VM bytecode execution','samples':rows,'sha256':{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in binaries.items()},'summary':{k:{m:statistics.median(r[m] for r in rows if r['name']==k) for m in ['ms','rss_kb']} for k in binaries}}
(e/'semantic-heap-performance.json').write_text(json.dumps(result,indent=2)+'\n')
print('SUMMARY',result['summary'])
