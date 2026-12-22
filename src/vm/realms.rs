//! ECMAScript realm records in the existing canonical JX-VM semantic heap.
//!
//! A realm owns a distinct global object and intrinsic constructors/prototypes.
//! All ObjectRef values belong to ONE Interpreter::heap; no parallel
//! interpreter and no mirrored payload. Native builtins retain their home
//! realm through a typed, reversible method-identity tag until the builtin
//! Value representation grows a first-class [[Realm]] field.
//!
//! Deliberately not a substitute for cross-realm guest Function/eval frames;
//! those need Agent 3's exact function-home-realm and continuation protocol.

use std::collections::{HashMap,HashSet};
use crate::vm::fast_hash::FxHashMap;
use crate::reference::interpreter::{ObjectRef,Value};
use crate::vm::helpers::{heap_get_mut,proto_of,set_proto_link};
use crate::vm::interpreter::Interpreter;

/// Registered per-realm roots. These reference the same physical VM heap.
#[derive(Debug,Clone)]
pub struct RealmRecord {
    pub id:u32,
    pub global:Value,
    /// Persistent declarative environment for global Script evaluation.
    /// A separate traced VM heap object, never an observable global property.
    pub global_lexical:Option<Value>,
    pub intrinsic_prototypes:FxHashMap<String,ObjectRef>,
    pub intrinsic_constructors:HashMap<String,Value>,
    /// Guest bytecode function IDs owned by this realm, independent of caller frames.
    pub guest_functions:HashSet<u32>,
    /// Cross-realm callable export table for this realm (ShadowRealm). The
    /// targets it holds are ordinary heap objects, so they are traced and
    /// relocated with every other realm root.
    pub shadowrealm:crate::vm::ops_shadowrealm::ShadowRealmExports,
}
impl RealmRecord {
    pub(crate) fn visit_values(&self,mut f:impl FnMut(&Value)) {
        f(&self.global);
        if let Some(v)=&self.global_lexical {f(v);}
        for value in self.intrinsic_constructors.values(){f(value);}
        self.shadowrealm.visit_values(&mut f);
    }
    pub(crate) fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)) {
        f(&mut self.global);
        if let Some(v)=self.global_lexical.as_mut(){f(v);}
        for value in self.intrinsic_constructors.values_mut(){f(value);}
        self.shadowrealm.visit_values_mut(&mut f);
    }
}

/// A temporary bridge for realm provenance on existing Value::BuiltinMethod.
/// This is an identity-bearing native function, not a copied RegExp prototype.
pub fn realm_builtin_name(realm:u32,method:&str)->String{
    format!("«realm:{realm}»{method}")
}
pub fn split_realm_builtin(method:&str)->Option<(u32,&str)>{
    let (n,base)=method.strip_prefix("«realm:")?.split_once('»')?;
    let realm=n.parse().ok()?;
    if base.is_empty(){return None;}
    Some((realm,base))
}
fn native_for_realm(realm:u32,method:&str)->Value{
    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:realm_builtin_name(realm,method)}
}
fn retag_native(realm:u32,v:&mut Value){
    if let Value::BuiltinMethod{method,..}=v{
        if split_realm_builtin(method).is_none(){
            *method=realm_builtin_name(realm,method);
        }
    }
}

impl Interpreter {
    fn vm_materialize_realm_intrinsics(&mut self)->Result<ObjectRef,String>{
        let obj_proto=self.object_prototype();
        // Populate all ordinary constructor intrinsic identities in this
        // realm exactly once, so a new realm record has a complete stable
        // snapshot even when a constructor is not yet used by guest code.
        for &name in crate::vm::helpers::BUILTIN_GLOBALS {
            if matches!(name,"NaN"|"Infinity"|"eval"|"Math"|"JSON"|"Reflect"|"Proxy") {continue;}
            if crate::vm::helpers::is_constructible_name(name)
                || matches!(name,"Function"|"Object"|"Array"|"String"|"Number"|"Boolean"|"RegExp"|"Symbol"|"Promise"|"Date"|"Map"|"Set"|"WeakMap"|"WeakSet"|"BigInt"|"SharedArrayBuffer"|"DataView"|"ArrayBuffer"){
                self.builtin_proto_for(name);
            }
        }
        self.builtin_proto_for("SuppressedError");
        // %ShadowRealm% and %ShadowRealm.prototype% are ordinary per-realm
        // intrinsics like every other constructor (spec SetDefaultGlobalBindings).
        self.sr_materialize()?;
        // ECMA-402 constructor prototypes are per-realm intrinsics, too.
        // Build them while the new realm's scoped prototype map is active,
        // before installing the namespace's tagged callable properties.
        for name in crate::vm::intl_support::INTL_CONSTRUCTORS {
            self.vm_intl_proto(&format!("Intl.{name}"));
        }
        Ok(obj_proto)
    }
    /// Real, independently allocated global and intrinsic identities. Creates
    /// no interpreter, no shadow heap and no AST evaluation. The first record
    /// captures the actual executing primary realm's already-installed globals.
    pub fn vm_create_realm(&mut self)->Result<Value,String>{
        if self.realms.is_empty(){
            let global=self.global_env.clone().ok_or("realm creation requires initialized global environment")?;
            self.vm_materialize_realm_intrinsics();
            let constructors=self.vm_realm_constructor_snapshot(&global)?;
            self.realms.push(RealmRecord{
                id:0,global,global_lexical:None,intrinsic_prototypes:self.builtin_protos.clone(),
                intrinsic_constructors:constructors,guest_functions:HashSet::new(),
                shadowrealm:Default::default(),
            });
        }
        let id=self.realms.len() as u32;
        // Temporarily scope the preexisting intrinsic builder's cache to a
        // fresh map. Every constructor/prototype uses exactly the existing
        // canonical allocation and ordinary own-property algorithms.
        let primary=std::mem::take(&mut self.builtin_protos);
        let built=(|| -> Result<(ObjectRef,FxHashMap<String,ObjectRef>),String>{
            let obj_proto=self.vm_materialize_realm_intrinsics()?;
            // All foreign intrinsics are real unique allocations. Retag
            // native function VALUES in the own fields to retain [[Realm]]
            // when detached or called with Function.prototype.call.
            let prototype_map=std::mem::take(&mut self.builtin_protos);
            let mut seen=HashSet::new();
            for &p in prototype_map.values(){
                if !seen.insert(p.0){continue;}
                let h=heap_get_mut(&mut self.heap,p)?;
                for v in &mut h.fields{retag_native(id,v);}
            }
            // Each native Error prototype already has its own constructor
            // and normal prototype inheritance from builtin_proto_for.
            // Retagging above binds that constructor to this realm. Do NOT
            // append a second constructor slot or shadow the normal descriptor.
            Ok((obj_proto,prototype_map))
        })();
        self.builtin_protos=primary;
        let (foreign_object_proto,prototypes)=built?;
        let shape=self.object_shape();
        let global_obj=self.heap.allocate(shape,0);
        set_proto_link(heap_get_mut(&mut self.heap,global_obj)?,Some(foreign_object_proto));
        let global=Value::Object(global_obj);
        self.vm_set_prop(global.clone(),Value::String("globalThis".into()),global.clone())?;
        self.property_attrs.insert((global_obj.0,"globalThis".into()),(true,false,true));
        // Unlike a var declaration, the global undefined intrinsic is
        // non-writable, non-enumerable and non-configurable in every realm.
        self.vm_set_prop(global.clone(),Value::String("undefined".into()),Value::Undefined)?;
        self.property_attrs.insert((global_obj.0,"undefined".into()),(false,false,false));
        // Install ALL exposed native constructors as separately identified
        // home-realm function values and register them as Realm roots.
        let mut constructors=HashMap::new();
        // The new realm's %ShadowRealm.prototype% was built inside the scoped
        // intrinsic map above; read the constructor back out of it (the live
        // `builtin_protos` is the PRIMARY realm's again by now).
        let foreign_sr_proto=prototypes.get("ShadowRealmPrototype").copied();
        for &name in crate::vm::helpers::BUILTIN_GLOBALS{
            // ShadowRealm is not a BuiltinMethod value: each realm owns a real
            // constructor object with its own %ShadowRealm.prototype%.
            if name=="ShadowRealm"{
                let ctor=match foreign_sr_proto{
                    Some(p)=>{
                        let h=crate::vm::helpers::heap_get(&self.heap,p)?;
                        match h.fields.first(){
                            Some(Value::Object(c))=>*c,
                            _=>return Err("foreign realm ShadowRealm prototype lost its constructor".into())
                        }
                    },
                    None=>return Err("foreign realm ShadowRealm prototype is not initialized".into())
                };
                let v=Value::Object(ctor);
                self.vm_set_prop(global.clone(),Value::String(name.into()),v.clone())?;
                self.property_attrs.insert((global_obj.0,name.to_string()),(true,false,true));
                constructors.insert(name.into(),v);
                continue;
            }
            let original=crate::vm::helpers::builtin_global(name);
            if let Some(v)=original {
                let v=match v {
                    Value::BuiltinMethod{method,..}=>native_for_realm(id,&method),
                    other=>other
                };
                self.vm_set_prop(global.clone(),Value::String(name.into()),v.clone())?;
                self.property_attrs.insert(
                    (global_obj.0,name.to_string()),
                    if matches!(name,"NaN"|"Infinity"){(false,false,false)}
                    else{(true,false,true)},
                );
                constructors.insert(name.into(),v);
            }
        }
        let suppressed=native_for_realm(id,"SuppressedError");
        self.vm_set_prop(global.clone(),Value::String("SuppressedError".into()),suppressed.clone())?;
        self.property_attrs.insert((global_obj.0,"SuppressedError".into()),(true,false,true));
        constructors.insert("SuppressedError".into(),suppressed);
        // GlobalEnvRecord contains a distinct DeclarativeRecord and ObjectRecord.
        // Keep the former as an independently GC-rooted object, with the
        // actual global object as its outer environment.
        let lex=self.vm_new_object()?;
        self.vm_set_prop(lex.clone(),Value::String("«outer»".into()),global.clone())?;
        self.realms.push(RealmRecord{id,global:global.clone(),global_lexical:Some(lex),intrinsic_prototypes:prototypes,intrinsic_constructors:constructors,guest_functions:HashSet::new(),shadowrealm:Default::default()});
        // Foreign Intl is an ordinary namespace Object, not an undefined
        // global or a callable constructor. Preserve home-realm identity for
        // each exported constructor and static function, including after
        // Function.prototype.call, while using the real foreign Object proto.
        self.vm_install_intl_global(global.clone())?;
        let intl=self.vm_get_prop(global.clone(),Value::String("Intl".into()))?;
        if let Value::Object(o)=intl {
            set_proto_link(heap_get_mut(&mut self.heap,o)?,Some(foreign_object_proto));
            let h=heap_get_mut(&mut self.heap,o)?;
            for v in &mut h.fields { retag_native(id,v); }
        }else{return Err("foreign Intl namespace was not created".into());}
        // The host record owns the independently allocated global. This is
        // also an ordinary object so users may observe all descriptors.
        let record=self.vm_new_object()?;
        self.vm_set_prop(record.clone(),Value::String("global".into()),global)?;
        let method=native_for_realm(id,"$262.evalScript");
        self.vm_set_prop(record.clone(),Value::String("evalScript".into()),method)?;
        Ok(record)
    }

    fn vm_realm_constructor_snapshot(&mut self,global:&Value)->Result<HashMap<String,Value>,String>{
        let mut out=HashMap::new();
        for &name in crate::vm::helpers::BUILTIN_GLOBALS {
            let v=self.vm_get_prop(global.clone(),Value::String(name.into()))?;
            if !matches!(v,Value::Undefined){out.insert(name.into(),v);}
        }
        Ok(out)
    }

    /// Each runtime-compiled function ID has a single defining realm.  The
    /// tag is stored in the RealmRecord (not a parallel heap or a second VM).
    /// IDs remain stable because the bytecode arena only appends functions.
    pub(crate) fn vm_register_realm_functions(&mut self,realm:u32,first:u32,end:u32)->Result<(),String>{
        if realm==0{return Ok(());}
        let record=self.realms.get_mut(realm as usize).ok_or("invalid guest function home realm")?;
        for fid in first..end {record.guest_functions.insert(fid);}
        Ok(())
    }
    /// Realm of a callable newTarget for GetPrototypeFromConstructor.
    /// The guest closure's bytecode function ID preserves its actual defining
    /// realm; tagged native intrinsics retain their original realm as well.
    pub(crate) fn vm_function_value_realm(&self,value:&Value)->u32{
        // GetFunctionRealm follows a Proxy's [[ProxyTarget]] without running
        // user code. In particular, a Proxy wrapping a foreign Function is
        // still FOREIGN when its own prototype getter returned a primitive.
        // Iteration bounds corrupted/cyclic host values without stack growth.
        let mut cur=value.clone();
        for _ in 0..128 {
            match &cur {
                Value::Closure{func,..}=>return self.vm_function_home_realm(*func as u32),
                Value::BuiltinMethod{method,..}=>
                    return split_realm_builtin(method).map_or(0,|(r,_)|r),
                Value::Object(o) if self.vm_is_proxy(&cur)
                    || crate::vm::helpers::has_bound_function_fields(&self.heap,*o)=>{
                    // GetFunctionRealm of Proxy or BoundFunction is the
                    // target's Realm. Neither access is an observable Get.
                    // Both use canonical heap [[Target]] slots; do not
                    // inspect `prototype` or invoke guest property getters.
                    let Some(next)=crate::vm::helpers::heap_get(&self.heap,*o)
                        .ok().and_then(|h|h.fields.first().cloned()) else{return 0;};
                    cur=next;
                },
                Value::Object(o) if crate::vm::helpers::is_closure(&self.heap,*o)=>{
                    return crate::vm::helpers::heap_get(&self.heap,*o).ok()
                        .and_then(|h|h.fields.first().cloned())
                        .map_or(0,|f|match f{
                            Value::Int(i) if i>=0=>self.vm_function_home_realm(i as u32),
                            Value::Float(f) if f>=0.&&f.fract()==0.=>self.vm_function_home_realm(f as u32),
                            _=>0,
                        });
                },
                _=>return 0,
            }
        }
        0
    }
    pub(crate) fn vm_function_home_realm(&self,fid:u32)->u32{
        self.realms.iter().skip(1)
            .find(|r|r.guest_functions.contains(&fid))
            .map_or(0,|r|r.id)
    }
    pub(crate) fn vm_current_guest_realm(&self)->u32{
        let Some(frame)=self.frames.last() else{return 0;};
        self.vm_function_home_realm(frame.func)
    }
    pub(crate) fn vm_global_for_realm(&self,realm:u32)->Option<Value>{
        if realm==0 {self.global_env.clone()}
        else {self.realms.get(realm as usize).map(|r|r.global.clone())}
    }
    /// A direct eval may begin in a realm global while the calling
    /// bytecode is primary.  Thereafter function ID, not dynamic scope,
    /// fixes its ECMAScript [[Realm]] across detached guest calls.
    pub(crate) fn vm_eval_home_realm(&self,env:&Option<Value>)->u32{
        if let Some(e)=env {
            if let Some(r)=self.realms.iter().skip(1)
                .find(|r|&r.global==e || r.global_lexical.as_ref()==Some(e)){return r.id;}
        }
        self.vm_current_guest_realm()
    }

    /// Constructor and prototype lookups must use the constructor's home
    /// realm, never the ambient caller's cache. A missing constructor is
    /// rejected rather than silently falling back to the primary realm.
    pub fn vm_realm_prototype(&self,realm:u32,ctor:&str)->Result<ObjectRef,String>{
        // The canonical object prototype is deliberately cached as
        // "ObjectPrototype"; the foreign Object constructor must expose
        // exactly that existing allocation, not create a second object.
        let ctor=if ctor=="Object"{"ObjectPrototype"}else{ctor};
        if realm==0{
            self.realms.first().and_then(|r|r.intrinsic_prototypes.get(ctor))
                .or_else(||self.builtin_protos.get(ctor)).copied()
                .ok_or_else(||format!("TypeError: missing primary intrinsic {ctor}"))
        }else{
            self.realms.get(realm as usize)
                .and_then(|r|r.intrinsic_prototypes.get(ctor)).copied()
                .ok_or_else(||format!("TypeError: foreign intrinsic {ctor} is not initialized"))
        }
    }
    pub fn vm_make_error_for_realm(&mut self,realm:u32,name:&str,message:&str)->Result<Value,String>{
        let proto=self.vm_realm_prototype(realm,name)?;
        let error=self.vm_make_error(name,message)?;
        if let Value::Object(o)=error{
            set_proto_link(heap_get_mut(&mut self.heap,o)?,Some(proto));
            Ok(Value::Object(o))
        }else{Err("TypeError: error allocation returned non-object".into())}
    }
    pub(crate) fn vm_realm_builtin_get(&mut self,realm:u32,base:&str,
        receiver:Value,key:Value)->Result<Value,String>{
        // [[Get]] of the realm's own prototype never materializes the wrong
        // caller-realm intrinsic. All other queries delegate to the existing
        // canonical ECMAScript built-in property handler.
        let n=crate::vm::helpers::prop_key_name(&crate::vm::helpers::prop_key(&key)?);
        // A foreign Object native has a real, realm-scoped mutable own
        // @@species data property (it is not the standard Array species
        // accessor). Do not reconstruct a pristine primary builtin while
        // reading an own property previously installed by assignment.
        if base=="Object" && Some(n.as_str())==
            crate::runtime::symbol::well_known_symbol("species")
                .map(|id|format!("@@symbol:{id}"))
                .as_deref()
        {
            if let Some(owner)=self.native_static_storage(&receiver,
                &crate::vm::helpers::PropKey::Name(n.clone()))? {
                return self.vm_get_prop(Value::Object(owner),key);
            }
        }
        if n=="prototype"{
            if let Ok(p)=self.vm_realm_prototype(realm,base){return Ok(Value::Object(p));}
        }
        // `C[@@species]` answers the constructor itself. The realm tag is
        // provenance, not identity, and `is_constructible_value` cannot see
        // through it — so a foreign realm's array would fail ArraySpeciesCreate
        // with "array species is not a constructor". Answer the untagged
        // intrinsic, which every constructor check recognizes.
        if let Some(species)=crate::runtime::symbol::well_known_symbol("species"){
            if n==format!("@@symbol:{species}")
                && matches!(base,"Array"|"Map"|"Set"|"ArrayBuffer"|"RegExp"|"TypedArray")
            {
                return Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:base.into()});
            }
        }
        let raw=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:base.into()};
        let mut value=self.vm_get_prop(raw,key)?;
        retag_native(realm,&mut value);
        if let Value::BuiltinMethod{receiver:br,..}=&mut value{
            // Native .call/.apply bind the actual receiver function, not a
            // reconstructed primary constructor.
            if matches!(n.as_str(),"call"|"apply"|"bind"){*br=Box::new(receiver);}
        }
        Ok(value)
    }
    /// Ordinary array results allocated by these standard native functions
    /// use the callee's Realm (CreateArrayFromList), not the caller's Realm.
    /// This does NOT apply to Array.prototype.map/filter, which use
    /// ArraySpeciesCreate and must follow the receiver's constructor.
    fn vm_rehome_native_array_result(&mut self, realm:u32, base:&str, result:Value)
        ->Result<Value,String>
    {
        if !matches!(base,
            "Object.keys"|"Object.values"|"Object.entries"|
            "Object.getOwnPropertyNames"|"Object.getOwnPropertySymbols"|
            "Reflect.ownKeys"
        ){return Ok(result);}
        let Value::Object(array)=result else{return Ok(result)};
        if !crate::vm::helpers::is_array(&self.heap,array){return Ok(result);}
        let home=self.vm_realm_prototype(realm,"Array")?;
        set_proto_link(heap_get_mut(&mut self.heap,array)?,Some(home));
        if base=="Object.entries"{
            // Each [key, value] pair is separately created by the same
            // native Object.entries algorithm, in the callee's Realm.
            let entries=crate::vm::helpers::heap_get(&self.heap,array)?.fields.clone();
            for entry in entries{
                if let Value::Object(pair)=entry {
                    if crate::vm::helpers::is_array(&self.heap,pair){
                        set_proto_link(heap_get_mut(&mut self.heap,pair)?,Some(home));
                    }
                }
            }
        }
        Ok(result)
    }

    pub(crate) fn vm_invoke_realm_builtin(&mut self,module:&crate::vm::bytecode::BytecodeModule,
        realm:u32,base:&str,receiver:Value,args:Vec<Value>)
        ->Result<crate::vm::ops_async::BuiltinOutcome,String>
    {
        use crate::vm::ops_async::BuiltinOutcome;
        // `new ShadowRealm()` is lowered as GetEnv("«new:ShadowRealm»") + Call,
        // and `builtin_global` resolves that marker to the realm-tagged
        // `«realm:0»ShadowRealm` value, so construction arrives here. It must be
        // handled before the realm-index check below: the very first realm
        // record is created BY this call.
        if base=="ShadowRealm"{
            // The constructor's home realm is the realm the `new` expression
            // runs in (the routing tag is always realm 0 for the lowerer's
            // `«new:…»` marker), while the instance's [[ShadowRealm]] slot gets
            // a brand new realm.
            let home=self.native_call_realm.unwrap_or_else(||self.vm_current_guest_realm());
            return Ok(BuiltinOutcome::Direct(self.sr_construct(home)?));
        }
        if self.realms.get(realm as usize).is_none(){
            return Err("TypeError: invalid or disposed native function realm".into());
        }
        if matches!(base,"RegExp"|"Array"|"Object"){
            return Ok(BuiltinOutcome::Direct(self.vm_construct_foreign_builtin(realm,base,&args)?));
        }
        if crate::vm::helpers::is_error_ctor(base){
            let msg=match args.first(){None|Some(Value::Undefined)=>String::new(),
                Some(v)=>self.render_val(v)};
            return Ok(BuiltinOutcome::Direct(self.vm_make_error_for_realm(realm,base,&msg)?));
        }
        if base=="$262.evalScript"{
            // HostEvalScript compiles as verified register bytecode and appends
            // it to the SAME interpreter arena.  Its environment and this
            // both refer to the foreign global; no AST interpreter/replay.
            let source=match args.first().cloned().unwrap_or(Value::Undefined){
                Value::String(src)=>src,
                _=>return Err("TypeError: evalScript requires a script source string".into())
            };
            let record=&self.realms[realm as usize];
            let global=record.global.clone();
            let lexical=record.global_lexical.clone().ok_or("missing global lexical realm environment")?;
            return match self.vm_eval_global_script(&source,lexical,global){
                Ok(true)=>Ok(BuiltinOutcome::Pushed),
                Ok(false)=>Ok(BuiltinOutcome::Direct(Value::Undefined)),
                Err(thrown)=>Ok(BuiltinOutcome::Raise(thrown)),
            };
        }
        if base=="eval"{
            // A detached or indirect foreign eval is a global Script in
            // the native function's defining realm.  It does not inherit
            // a caller's lexical environment, even from a guest callback.
            let input=args.first().cloned().unwrap_or(Value::Undefined);
            let Value::String(source)=input else{return Ok(BuiltinOutcome::Direct(input));};
            let record=&self.realms[realm as usize];
            let global=record.global.clone();
            let lexical=record.global_lexical.clone().ok_or("missing global lexical realm environment")?;
            // Indirect eval has a FRESH EvalDeclarativeEnvironment whose outer
            // is the persistent global lexical record. It sees earlier Script
            // declarations but its own let/const do not persist.
            return match self.vm_eval(&source,Some(lexical),global,false) {
                Ok(true)=>Ok(BuiltinOutcome::Pushed),
                Ok(false)=>Ok(BuiltinOutcome::Direct(Value::Undefined)),
                Err(thrown)=>Ok(BuiltinOutcome::Raise(thrown)),
            };
        }
        // Observable foreign natives with nested callbacks still require a
        // saved native-home-realm continuation to avoid losing [[Realm]].
        let prior_depth=self.frames.len();
        let previous=self.native_call_realm.replace(realm);
        let result=self.call_builtin(module,base,receiver,args);
        self.native_call_realm=previous;
        match result {
            Ok(BuiltinOutcome::Direct(value))=>{
                Ok(BuiltinOutcome::Direct(self.vm_rehome_native_array_result(realm,base,value)?))
            },
            Err(e) if crate::vm::helpers::js_exception(&e).is_some()=>{
                let (kind,message)=crate::vm::helpers::js_exception(&e).unwrap();
                Ok(BuiltinOutcome::Raise(self.vm_make_error_for_realm(realm,kind,message)?))
            },
            // Permit *only* array builtin callbacks with a canonical caller
            // frame carrying the typed native-home RealmID continuation.
            // Each subsequent callback park reuses that same rooted state.
            // All other natives still fail closed rather than losing Realm.
            Ok(BuiltinOutcome::Pushed) if self.frames.len()==prior_depth+1
                && self.frames.get(prior_depth-1)
                    .and_then(|f|f.pending_collection.last())
                    .is_some_and(|c|match c{
                        crate::vm::ops_classes::CollectionCallback::ArrayForEach(s)=>{
                            let native_array=matches!(base,
                                "Array.from"|"Array.map"|"Array.filter"|"Array.flatMap"|
                                "Array.forEach"|"Array.some"|"Array.every"|"Array.find"|
                                "Array.findIndex"|"Array.findLast"|"Array.findLastIndex"|
                                "Array.reduce"|"Array.reduceRight")
                                && s.native_realm==Some(realm);
                            // Function.prototype.call merely forwards the
                            // original builtin invocation. Its own home Realm
                            // can differ from that of the target function.
                            // It adds no post-callback work, so the typed
                            // *inner* array continuation remains authoritative.
                            let forwarding_call=matches!(base,"FunctionProto.call")
                                && s.native_realm.is_some();
                            native_array || forwarding_call
                        }
                        _=>false
                    })=>{
                Ok(BuiltinOutcome::Pushed)
            },
            Ok(BuiltinOutcome::Pushed)=>Err("TypeError: foreign native guest-call continuation requires home-realm preservation".into()),
            other=>other,
        }
    }
    /// [[Construct]] on a native function defined by another realm. The
    /// object is created by the SAME canonical builtin constructor and
    /// given its home realm's real prototype. Unsupported guest-observable
    /// constructor arguments are rejected by the canonical algorithm, not
    /// replayed in an AST evaluator.
    pub(crate) fn vm_construct_foreign_builtin(
        &mut self,realm:u32,base:&str,args:&[Value]
    )->Result<Value,String>{
        // `new ShadowRealm()` reaches here through the `«realm:…»` routing tag
        // (see `helpers::builtin_global` and `ops_shadowrealm::CTOR_METHOD`).
        if base=="ShadowRealm"{
            let _ = realm;
            return self.sr_construct(realm);
        }
        if crate::vm::helpers::is_error_ctor(base){
            let msg=match args.first(){None|Some(Value::Undefined)=>String::new(),
                Some(v)=>self.render_val(v)};
            return self.vm_make_error_for_realm(realm,base,&msg);
        }
        // A Proxy exotic object has the target's [[Prototype]]; do not
        // rewrite it to a fictitious foreign Proxy.prototype. The proxy's
        // home-realm identity is determined through its target function.
        if base=="Proxy" { return self.vm_construct_builtin(base,args); }
        if !matches!(base,"Object"|"Array"|"RegExp"|"Date"|"Function"
            |"ArrayBuffer"|"SharedArrayBuffer"|"DataView"|"Number"|"String"|"Boolean")
            && !crate::vm::helpers::is_typed_array_name(base)
            && !crate::vm::intl_support::is_intl_constructor(base)
        {
            return Err(format!("TypeError: cross-realm {base} constructor requires resumable native builtins"));
        }
        if base=="Function"{
            // The Function constructor compiles guest source, so it must run
            // with the FOREIGN realm as its native home: the resulting
            // closure's environment is that realm's global object (ES
            // 19.2.1.1 with NewTarget's Realm).
            let previous=self.native_call_realm.replace(realm);
            let result=self.vm_construct_function(args);
            self.native_call_realm=previous;
            return result;
        }
        let result=self.vm_construct_builtin(base,args)?;
        if base=="Object" && matches!(args.first(),Some(Value::Object(_))){
            return Ok(result);
        }
        if let Value::Object(o)=result{
            let home=self.vm_realm_prototype(realm,base)?;
            set_proto_link(heap_get_mut(&mut self.heap,o)?,Some(home));
            Ok(Value::Object(o))
        }else{Ok(result)}
    }
    pub(crate) fn vm_realm_regexp_prototype_matches(&self,o:ObjectRef)->bool {
        let realm=self.native_call_realm.unwrap_or(0);
        let found=if realm==0{
            self.builtin_protos.get("RegExp").copied()
        }else{
            self.realms.get(realm as usize).and_then(|r|r.intrinsic_prototypes.get("RegExp")).copied()
        };
        found==Some(o)
    }
    pub(crate) fn vm_home_instanceof(&mut self,left:Value,realm:u32,base:&str)->Result<bool,String>{
        let p=self.vm_realm_prototype(realm,base)?;
        let Value::Object(o)=left else{return Ok(false)};
        let mut cur=proto_of(crate::vm::helpers::heap_get(&self.heap,o)?);
        for _ in 0..=self.heap.object_count(){
            match cur{
                Some(x) if x==p=>return Ok(true),
                Some(x)=>cur=proto_of(crate::vm::helpers::heap_get(&self.heap,x)?),
                None=>return Ok(false),
            }
        }
        Err("TypeError: prototype cycle in realm instanceof".into())
    }
}
