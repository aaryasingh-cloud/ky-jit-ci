// JX-VM Tier-0 array hot paths — semantic regression tests for the
// element load/store, length, push/pop and iteration fast paths in
// `src/vm/ops_arrays.rs` (dense packed fast paths, per-shape element-kind
// facts, callback-time mutation observers).
//
// Every case runs through `run_source`, i.e. the real bytecode VM path.
// Each case returns a value that is compared exactly, so any observable
// change in hole/length/proto/descriptor semantics fails loudly.

use jx_ir::runtime::value::Value;

fn run(src: &str) -> Value {
    jx_ir::vm::source::run_source(src).expect("vm run failed")
}

fn s(src: &str) -> String {
    match run(src) {
        Value::String(s) => s.to_string(),
        other => format!("{other:?}"),
    }
}

// ── element kinds: smi / double / object / string ───────────────────────────

#[test]
fn packed_read_across_element_kinds() {
    assert_eq!(
        s(r#"
        var a=[10,20,30]; var d=[0.5,1.5,2.25]; var o=[{v:1},{v:2}];
        var t=[true,false];
        var n=[null,undefined];
        var s="";
        for(var i=0;i<a.length;i++)s+=a[i]+",";
        for(var i=0;i<d.length;i++)s+=d[i]+",";
        for(var i=0;i<o.length;i++)s+=o[i].v+",";
        for(var i=0;i<t.length;i++)s+=t[i]+",";
        s+=n[0]+","+n[1];
        return s;
    "#),
        "10,20,30,0.5,1.5,2.25,1,2,true,false,null,undefined"
    );
}

#[test]
fn packed_store_across_element_kinds() {
    assert_eq!(
        s(r#"
        var a=[0,0,0];
        a[0]=1; a[1]=2.5; a[2]={v:3};
        var out=a[0]+","+a[1]+","+a[2].v+"|"+a.length;
        var b=[]; b[0]="x"; b[1]=1; b[2]=undefined;
        return out+"|"+b.length+"|"+(1 in b);
    "#),
        "1,2.5,3|3|3|true"
    );
}

#[test]
fn kind_promotion_is_per_element() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        a[1]=a[1]+0.5;            // slot 1 becomes a float
        var seen=[];
        seen.push(a[0]); seen.push(a[1]); seen.push(a[2]);
        a[2]={k:9};
        seen.push(a[2].k);
        return seen.join(",");
    "#),
        "1,2.5,3,9"
    );
}

#[test]
fn object_slots_keep_identity_across_iteration() {
    assert_eq!(
        s(r#"
        var keep=[]; for(var i=0;i<4;i++)keep.push({v:i});
        var same=true;
        for(var j=0;j<keep.length;j++) if(keep[j].v!==j) same=false;
        // re-read the same slot twice: identity must be stable
        return same + "|" + (keep[2]===keep[2]) + "|" + (keep[2]!==keep[3]);
    "#),
        "true|true|true"
    );
}

// ── holes: reads, `in`, iteration, deletion ─────────────────────────────────

#[test]
fn hole_reads_as_undefined_and_is_not_an_index() {
    assert_eq!(
        s(r#"
        var a=[1,,3];
        return a[0]+","+a[1]+","+a[2]+"|"+(0 in a)+","+(1 in a)+","+(2 in a);
    "#),
        "1,undefined,3|true,false,true"
    );
}

#[test]
fn hole_skipped_by_foreach_but_visited_by_find() {
    assert_eq!(
        s(r#"
        var a=[1,,3];
        var seen=[]; a.forEach(function(v,i){seen.push(i+":"+v);});
        var f=a.find(function(v){return v===undefined;});
        var fi=a.findIndex(function(v){return v===undefined;});
        return seen.join(";")+"|"+f+"|"+fi;
    "#),
        "0:1;2:3|undefined|1"
    );
}

#[test]
fn hole_excluded_from_indexof_but_found_by_includes() {
    assert_eq!(
        s(r#"
        var a=[1,,3];
        return a.indexOf(undefined)+"|"+a.includes(undefined)+"|"+a.lastIndexOf(3);
    "#),
        "-1|true|2"
    );
}

#[test]
fn deleted_slot_becomes_a_hole() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        delete a[1];
        return a[1]+"|"+(1 in a)+"|"+a.length+"|"+Object.keys(a).join(",");
    "#),
        "undefined|false|3|0,2"
    );
}

#[test]
fn grow_by_length_leaves_a_hole_tail() {
    assert_eq!(
        s(r#"
        var a=[1,2]; a.length=4;
        return a.length+","+a[3]+","+(3 in a)+","+a.join(",");
    "#),
        "4,undefined,false,1,2,,"
    );
}

// ── length: reads, truncation, growth, the 2^32 boundary ───────────────────

#[test]
fn length_tracks_push_and_pop() {
    assert_eq!(
        s(r#"
        var a=[];
        var n1=a.push(1); var n2=a.push(2,3); var p=a.pop();
        return n1+","+n2+","+p+","+a.length+","+a.join(",");
    "#),
        "1,3,3,2,1,2"
    );
}

#[test]
fn length_shrink_truncates_and_cannot_regrow_elements() {
    assert_eq!(
        s(r#"
        var a=[1,2,3,4,5];
        a.length=2;
        var gone=a[4]===undefined && !(4 in a);
        a.length=5;
        return a.length+","+a.join(",")+","+gone;
    "#),
        "5,1,2,,,,true"
    );
}

#[test]
fn index_write_extends_length() {
    assert_eq!(
        s(r#"
        var a=[1];
        a[3]=4;
        return a.length+","+(2 in a)+","+a[3];
    "#),
        "4,false,4"
    );
}

#[test]
fn two_pow_32_minus_one_is_a_named_property_not_an_index() {
    assert_eq!(
        s(r#"
        var a=[1,2];
        a[4294967294]=5;                 // last canonical index
        a[4294967295]="name-key";        // 2^32-1: NOT an array index
        return a.length+","+a[4294967294]+","+a[4294967295];
    "#),
        "4294967295,5,name-key"
    );
}

#[test]
fn negative_and_fractional_indices_are_property_keys() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        a[-1]=9; a[1.5]="half"; a["01"]="zero-one";
        return a[-1]+","+a[1.5]+","+a["01"]+","+a.length+","+a[1];
    "#),
        "9,half,zero-one,3,2"
    );
}

// ── push / pop / shift / unshift fast paths ─────────────────────────────────

#[test]
fn pop_returns_the_last_slot_and_a_hole_reads_undefined() {
    assert_eq!(
        s(r#"
        var a=[1,,3];
        var x=a.pop(); var y=a.pop(); var z=a.pop(); var w=a.pop();
        return x+","+y+","+z+","+w+","+a.length;
    "#),
        "3,undefined,1,undefined,0"
    );
}

#[test]
fn shift_and_unshift_preserve_order() {
    assert_eq!(
        s(r#"
        var a=[2,3];
        var n=a.unshift(1); var f=a.shift();
        return n+","+f+","+a.join(",")+","+a.length;
    "#),
        "3,1,2,3,2"
    );
}

#[test]
fn push_then_iterate_reads_the_appended_elements() {
    assert_eq!(
        s(r#"
        var a=[1,2];
        a.push(3,4,5);
        var t=0; for(var i=0;i<a.length;i++) t+=a[i];
        return t+","+a.length;
    "#),
        "15,5"
    );
}

// ── iteration helpers, including callback-time mutation ────────────────────

#[test]
fn foreach_sees_elements_appended_by_the_callback() {
    assert_eq!(
        s(r#"
        var a=[1,2];
        var seen=[];
        a.forEach(function(v,i){ seen.push(v); if(i===0) a.push(3); });
        return seen.join(",")+"|"+a.length;
    "#),
        "1,2|3"
    );
}

#[test]
fn foreach_revalidates_holes_deleted_by_the_callback() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        var seen=[];
        a.forEach(function(v,i){ seen.push(v); if(i===0) delete a[1]; });
        return seen.join(",")+"|"+(1 in a);
    "#),
        "1,3|false"
    );
}

#[test]
fn foreach_revalidates_a_getter_installed_mid_iteration() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        var seen=[];
        a.forEach(function(v,i){
            seen.push(i+":"+v);
            if(i===0) Object.defineProperty(a,"2",{get:function(){return "late";}});
        });
        return seen.join(";");
    "#),
        "0:1;1:2;2:late"
    );
}

#[test]
fn foreach_revalidates_a_length_shrink_mid_iteration() {
    assert_eq!(
        s(r#"
        var a=[1,2,3,4];
        var seen=[];
        a.forEach(function(v,i){ seen.push(v); if(i===0) a.length=2; });
        return seen.join(",")+"|"+a.length;
    "#),
        "1,2|2"
    );
}

#[test]
fn map_filter_reduce_cover_kinds_and_mutation() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        var m=a.map(function(v){return v*2;});
        var f=a.filter(function(v){return v!==2;});
        var r=a.reduce(function(x,y){return x+y;},0);
        var rr=a.reduceRight(function(x,y){return x+"<"+y;});
        return m.join(",")+"|"+f.join(",")+"|"+r+"|"+rr;
    "#),
        "2,4,6|1,3|6|3<2<1"
    );
}

#[test]
fn for_of_iterates_packed_and_holey_arrays() {
    assert_eq!(
        s(r#"
        var packed=[1,2,3]; var holey=[1,,3];
        var a="",b="";
        for(var v of packed) a+=v+",";
        for(var v of holey) b+=v+",";
        return a+"|"+b;
    "#),
        "1,2,3,|1,undefined,3,"
    );
}

#[test]
fn species_controls_map_and_filter_output() {
    assert_eq!(
        s(r#"
        class MyArray extends Array {
          static get [Symbol.species]() { return Array; }
        }
        var m=new MyArray(1,2,3);
        var r=m.map(function(v){return v*2;});
        return (r instanceof Array)+","+(r instanceof MyArray)+","+r.join(",");
    "#),
        "true,false,2,4,6"
    );
}

// ── observable prototype / descriptor / integrity state ────────────────────

#[test]
fn own_index_wins_over_a_prototype_getter() {
    assert_eq!(
        s(r#"
        var a=[1,,3];
        Object.defineProperty(Array.prototype,"1",{get:function(){return "proto";},configurable:true});
        var read=a[1];
        var inTest=1 in a;
        var seen="";
        a.forEach(function(v,i){ seen+=i+":"+v+";"; });
        delete Array.prototype[1];
        return read+","+inTest+","+seen;
    "#),
        "proto,true,0:1;1:proto;2:3;"
    );
}

#[test]
fn frozen_array_reads_normally_and_rejects_writes() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        Object.freeze(a);
        var t=0; for(var i=0;i<a.length;i++) t+=a[i];
        a[0]=99; var wrote=a[0]===99;
        var seen=[]; a.forEach(function(v){seen.push(v);});
        return t+","+wrote+","+seen.join(",");
    "#),
        "6,false,1,2,3"
    );
}

#[test]
fn proxy_receiver_dispatches_traps() {
    assert_eq!(
        s(r#"
        var log=[];
        var p=new Proxy([1,2,3],{
          get:function(t,k){ log.push("g:"+String(k)); return t[k]; },
          set:function(t,k,v){ log.push("s:"+String(k)); t[k]=v; return true; }
        });
        p[1]=42;
        return log.join(",")+","+p[1];
    "#),
        "s:1,42"
    );
}

// ── dense search / join / copy helpers stay exact on mixed inputs ──────────

#[test]
fn packed_search_helpers() {
    assert_eq!(
        s(r#"
        var a=[1,2,3,2];
        return a.indexOf(2)+","+a.lastIndexOf(2)+","+a.includes(3)+","+a.includes(9)
             +","+a.at(0)+","+a.at(-1)+","+a.at(9);
    "#),
        "1,3,true,false,1,2,undefined"
    );
}

#[test]
fn slice_copy_reverse_fill_copywithin() {
    assert_eq!(
        s(r#"
        var a=[1,2,3,4,5];
        return a.slice(1,3).join(",")+"|"+a.reverse().join(",")+"|"
             +a.copyWithin(0,2).join(",")+"|"+a.fill(9,1,2).join(",");
    "#),
        "2,3|5,4,3,2,1|3,2,1,2,1|3,9,1,2,1"
    );
}
// ── logical-length override (sparse) paths: the flag-set branch of the
//    single-resolution length / push / pop readers must defer to the
//    canonical sidecar, never to the dense prefix ─────────────────────────

#[test]
fn sparse_length_override_reads_the_logical_length() {
    assert_eq!(
        s(r#"
        var a=[1,2,3]; a[10]=11;
        return a.length+","+a.join(",")+","+a[10]+","+a[1];
    "#),
        "11,1,2,3,,,,,,,,11,11,2"
    );
}

#[test]
fn sparse_push_and_pop_use_the_canonical_path() {
    assert_eq!(
        s(r#"
        var a=[1,2,3]; a[10]=11;
        var n=a.push(12);
        var v=a.pop();
        return n+","+v+","+a.length+","+a.join(",");
    "#),
        "12,12,11,1,2,3,,,,,,,,11"
    );
}

#[test]
fn store_far_beyond_the_dense_prefix_grows_with_holes() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        a[20000]=7;
        return a.length+","+a[20000]+","+a[1]+","+a[19999]+","+(19999 in a);
    "#),
        "20001,7,2,undefined,false"
    );
}

#[test]
fn prototype_accessor_beyond_length_is_observable() {
    assert_eq!(
        s(r#"
        Object.defineProperty(Array.prototype,'50',{get:function(){return 'GP50';},configurable:true});
        var b=[1,2,3];
        var r50=String(b[50]);
        var n=b.push(4);
        var j=b.join(",");
        var p=String(b.pop());
        return r50+","+n+","+j+","+p;
    "#),
        "GP50,4,1,2,3,4,4"
    );
}

#[test]
fn prototype_numeric_entry_does_not_shadow_own_elements() {
    assert_eq!(
        s(r#"
        Array.prototype[1]='P1';
        var b=[1,2,3];
        var one=String(b[1]);
        var n=b.push(9);
        var j=b.join(",");
        var inc=b.includes(2);
        delete Array.prototype[1];
        return one+","+n+","+j+","+inc;
    "#),
        "2,4,1,2,3,9,true"
    );
}

#[test]
fn prototype_named_property_keeps_dense_append_exact() {
    assert_eq!(
        s(r#"
        Array.prototype.foo='BAR';
        var a=[1,2,3];
        var j=a.join(",");
        var n=a.push(4);
        var p=String(a.pop());
        return j+","+n+","+p+","+a.foo+","+a.length;
    "#),
        "1,2,3,4,4,BAR,3"
    );
}

// ── frozen / sealed / non-extensible receivers ─────────────────────────────

#[test]
fn frozen_array_rejects_push_pop_and_write() {
    assert_eq!(
        s(r#"
        var f=[1,2,3]; Object.freeze(f);
        var out=[];
        try{ f.push(4); out.push('push=ok'); }catch(e){ out.push('push=THROW'); }
        try{ out.push('pop='+String(f.pop())); }catch(e){ out.push('pop=THROW'); }
        try{ f[0]=9; out.push('set='+f[0]); }catch(e){ out.push('set=THROW'); }
        out.push('len='+f.length);
        return out.join(",");
    "#),
        "push=THROW,pop=THROW,set=1,len=3"
    );
}

#[test]
fn sealed_array_rejects_push_but_allows_write() {
    assert_eq!(
        s(r#"
        var g=[1,2,3]; Object.seal(g);
        var out=[];
        try{ g.push(4); out.push('push=ok'); }catch(e){ out.push('push=THROW'); }
        try{ g[0]=9; out.push('set='+g[0]); }catch(e){ out.push('set=THROW'); }
        out.push('len='+g.length);
        return out.join(",");
    "#),
        "push=THROW,set=9,len=3"
    );
}

#[test]
fn non_extensible_array_rejects_push_but_allows_write() {
    assert_eq!(
        s(r#"
        var h=[1,2,3]; Object.preventExtensions(h);
        var out=[];
        try{ h.push(4); out.push('push=ok'); }catch(e){ out.push('push=THROW'); }
        try{ h[0]=9; out.push('set='+h[0]); }catch(e){ out.push('set=THROW'); }
        out.push('len='+h.length);
        return out.join(",");
    "#),
        "push=THROW,set=9,len=3"
    );
}

// ── sparse search / iteration: a hole is not an own property ───────────────

#[test]
fn sparse_search_helpers_see_holes_as_absent() {
    assert_eq!(
        s(r#"
        var s=[1,2,3]; s[10]=11;
        return s.includes(11)+","+s.includes(undefined)+","+s.indexOf(11)+","+s.lastIndexOf(11)+","+s.join(",");
    "#),
        "true,true,10,10,1,2,3,,,,,,,,11"
    );
}

#[test]
fn sparse_foreach_visits_only_present_indices() {
    assert_eq!(
        s(r#"
        var s=[1,2,3]; s[10]=11;
        var out=[];
        s.forEach(function(v,i){ out.push(i+'='+v); });
        return out.join(";");
    "#),
        "0=1;1=2;2=3;10=11"
    );
}

// ── length shrink / regrow ─────────────────────────────────────────────────

#[test]
fn length_shrink_then_regrow_leaves_holes() {
    assert_eq!(
        s(r#"
        var t=[1,2,3,4,5]; t.length=2;
        var a=t.length+","+String(t[2])+","+t.join(",");
        t.length=4;
        return a+"|"+t.length+","+String(t[2])+","+t.join(",");
    "#),
        "2,undefined,1,2|4,undefined,1,2,,"
    );
}

#[test]
fn grow_by_length_then_push_appends_after_the_holes() {
    assert_eq!(
        s(r#"
        var u=[1]; u.length=5; u.push(6);
        return u.length+","+u.join(",")+","+String(u[4])+","+(4 in u);
    "#),
        "6,1,,,,,6,undefined,false"
    );
}

#[test]
fn array_like_length_is_the_length_property() {
    assert_eq!(
        s(r#"
        var o={0:'a',1:'b',length:2};
        return o.length+","+o[0]+","+o[1];
    "#),
        "2,a,b"
    );
}

// ── element-kind churn and moving-GC stress ───────────────────────────────

#[test]
fn element_kind_churn_keeps_values_exact() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        var out=[];
        a[0]=1.5; out.push(a.join(","));
        a[1]={x:1}; out.push(a.join(","));
        a[2]='s'; out.push(a.join(","));
        a[0]=true; out.push(a.join(","));
        a[1]=null; out.push(a.join(","));
        a[2]=undefined; out.push(a.join(","));
        delete a[1]; out.push(a.join(",")+"|"+a.length);
        a[1]=7; out.push(a.join(","));
        a.length=1; out.push(a.join(",")+"|"+a.length);
        a.push(9,10); out.push(a.join(",")+"|"+a.length);
        a[5]=11; out.push(a.join(",")+"|"+a.length);
        out.push(String(a[2])+"|"+String(a[3])+"|"+String(a[4]));
        return out.join(";");
    "#),
        "1.5,2,3;1.5,[object Object],3;1.5,[object Object],s;true,[object Object],s;true,,s;true,,;true,,|3;true,7,;true|1;true,9,10|3;true,9,10,,,11|6;10|undefined|undefined"
    );
}

#[test]
fn moving_gc_stress_keeps_element_identity() {
    assert_eq!(
        s(r#"
        var keep=[];
        var out=[];
        for (var round=0; round<6; round++) {
          var a=[];
          for (var i=0;i<200;i++) a.push({r:round,i:i});
          for (var i=0;i<200;i+=3) a[i]={r:round,i:i*2};
          var s=0;
          for (var i=0;i<a.length;i++) s+=a[i].i;
          keep.push(a);
          out.push(round+':'+s+':'+a.length);
        }
        var t=0; for (var i=0;i<keep.length;i++) t+=keep[i].length;
        return out.join(",")+"|keep="+keep.length+"|total="+t;
    "#),
        "0:26533:200,1:26533:200,2:26533:200,3:26533:200,4:26533:200,5:26533:200|keep=6|total=1200"
    );
}

#[test]
fn interleaved_kinds_and_holes_across_a_long_run() {
    assert_eq!(
        s(r#"
        var a=[];
        for (var i=0;i<50;i++){ a.push(i%3===0?i:(i%3===1?i+0.5:{v:i})); }
        var n=a.length;
        var m=a.map(function(v){return typeof v==='object'?'o':String(v);}).join(",");
        for (var i=0;i<50;i+=7) delete a[i];
        var j=a.join(",");
        var q=a.includes(21)+","+a.indexOf(35)+","+a.lastIndexOf(35);
        a.length=10;
        return n+"|"+m+"|"+j+"|"+q+"|"+a.length+","+a.join(",");
    "#),
        "50|0,1.5,o,3,4.5,o,6,7.5,o,9,10.5,o,12,13.5,o,15,16.5,o,18,19.5,o,21,22.5,o,24,25.5,o,27,28.5,o,30,31.5,o,33,34.5,o,36,37.5,o,39,40.5,o,42,43.5,o,45,46.5,o,48,49.5|,1.5,[object Object],3,4.5,[object Object],6,,[object Object],9,10.5,[object Object],12,13.5,,15,16.5,[object Object],18,19.5,[object Object],,22.5,[object Object],24,25.5,[object Object],27,,[object Object],30,31.5,[object Object],33,34.5,,36,37.5,[object Object],39,40.5,[object Object],,43.5,[object Object],45,46.5,[object Object],48,|false,-1,-1|10,,1.5,[object Object],3,4.5,[object Object],6,,[object Object],9"
    );
}
