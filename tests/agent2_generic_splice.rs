use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn splice_generic_uses_live_property_traps_and_preserves_holes() {
    let script = r#"
        function check() {
            const log = [];
            const target={ length:4, 0:'a', 2:'c', 3:'d' };
            const proxy=new Proxy(target,{
                get(o,k,r){if(k==='length'||String(k)==='1'||String(k)==='2'||String(k)==='3')log.push('get:'+String(k));return Reflect.get(o,k,r);},
                has(o,k){log.push('has:'+String(k));return Reflect.has(o,k);},
                set(o,k,v,r){log.push('set:'+String(k));return Reflect.set(o,k,v,r);},
                deleteProperty(o,k){log.push('delete:'+String(k));return Reflect.deleteProperty(o,k);}
            });
            const removed=Array.prototype.splice.call(proxy,1,2,'b','B');
            if(removed.length!==2||(0 in removed)||removed[1]!=='c')return false;
            if(target.length!==4||target[0]!=='a'||target[1]!=='b'||target[2]!=='B'||target[3]!=='d')return false;
            if(log.join('|').indexOf('get:length')<0||log.join('|').indexOf('has:1')<0||log.join('|').indexOf('has:2')<0)return false;
            let seen=[];
            const ob={length:{valueOf(){seen.push('length');return 3;}},0:10,2:30};
            const start={valueOf(){seen.push('start');return 1;}};
            const del={valueOf(){seen.push('delete');return 1;}};
            const r=Array.prototype.splice.call(ob,start,del,20);
            if(seen.join(',')!=='length,start,delete'||r.length!==1||(0 in r))return false;
            if(ob.length!==3||ob[1]!==20||ob[2]!==30)return false;
            const ar=[1,2,3,4];delete ar[1];const d=ar.splice(1,2,8);
            if(d.length!==2||(0 in d)||d[1]!==3||ar.join(',')!=='1,8,4')return false;
            let speciesCount=0;
            const x=[1,2,3];x.constructor={ [Symbol.species]:function Species(n){speciesCount++;this.length=n;} };
            const out=x.splice(1,1,9);
            if(speciesCount!==1||Array.isArray(out)||out[0]!==2||out.length!==1||x.join(',')!=='1,9,3')return false;
            const y=[1,2,3,4];const yy=y.splice(-2,1);if(yy[0]!==3||y.join(',')!=='1,2,4')return false;
            return true;
        }
        return check();
    "#;
    assert_eq!(run_source(script).unwrap(), Value::Bool(true));
}
