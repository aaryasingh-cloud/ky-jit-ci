use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn native_temporal_super_preserves_subclass_prototype_and_exact_slots() {
    let js=r#"
    class CustomInstant extends Temporal.Instant {}
    const instance=new CustomInstant(0n);
    if (instance.epochNanoseconds!==0n) return false;
    if (Object.getPrototypeOf(instance)!==CustomInstant.prototype) return false;
    if (!(instance instanceof CustomInstant)) return false;
    if (!(instance instanceof Temporal.Instant)) return false;
    class Explicit extends Temporal.Instant {
      constructor(v){super(v);}
    }
    const x=new Explicit(100n);
    return x.epochNanoseconds===100n && x.add({nanoseconds:5}).epochNanoseconds===105n;
    "#;
    assert_eq!(run_source(js).unwrap(),Value::Bool(true));
}

#[test]
fn native_temporal_static_members_are_inherited_and_ignore_subclass_receiver() {
    let js=r#"
    class CustomInstant extends Temporal.Instant {
      constructor(...args){super(...args);}
    }
    for(const method of ['from','fromEpochMilliseconds','fromEpochNanoseconds']){
      if(CustomInstant[method]!==Temporal.Instant[method])return false;
    }
    const a=CustomInstant.fromEpochNanoseconds(10n);
    const b=CustomInstant.fromEpochMilliseconds(10);
    if(Object.getPrototypeOf(a)!==Temporal.Instant.prototype)return false;
    if(Object.getPrototypeOf(b)!==Temporal.Instant.prototype)return false;
    return a.epochNanoseconds===10n && b.epochNanoseconds===10000000n;
    "#;
    assert_eq!(run_source(js).unwrap(),Value::Bool(true));
}

#[test]
fn native_temporal_subclass_instance_methods_ignore_species_and_overrides() {
    let js=r#"
    class Sub extends Temporal.Instant {}
    const x=new Sub(10n);
    Object.defineProperty(x,'constructor',{get(){throw new Error('must not get constructor')}});
    const a=x.add({nanoseconds:5});
    const b=x.subtract({nanoseconds:5});
    const c=x.round({smallestUnit:'second',roundingMode:'ceil'});
    return a.epochNanoseconds===15n &&
       b.epochNanoseconds===5n &&
       c.epochNanoseconds===1000000000n &&
       Object.getPrototypeOf(a)===Temporal.Instant.prototype &&
       Object.getPrototypeOf(b)===Temporal.Instant.prototype &&
       Object.getPrototypeOf(c)===Temporal.Instant.prototype;
    "#;
    assert_eq!(run_source(js).unwrap(),Value::Bool(true));
}

#[test]
fn temporal_brand_is_native_slot_not_mutable_shape_name() {
    let js=r#"
    const instance=new Temporal.Instant(10n);
    instance.constructor=7;
    instance.extra='shape transition';
    if(instance.add({nanoseconds:5}).epochNanoseconds!==15n)return false;
    Object.defineProperty(instance,'constructor',{get(){throw Error('must not read constructor')}});
    const next=instance.subtract({nanoseconds:5});
    if(next.epochNanoseconds!==5n)return false;
    if(Object.getPrototypeOf(next)!==Temporal.Instant.prototype)return false;
    const fake=Object.create(Temporal.Instant.prototype);
    let bad=false;
    try{Temporal.Instant.prototype.add.call(fake,{nanoseconds:5})}catch(e){bad=e instanceof TypeError}
    return bad;
    "#;
    assert_eq!(run_source(js).unwrap(),Value::Bool(true));
}
