function check(v){if(!v)throw new Error("splice");}
let a=[1,2,3,4];let r=a.splice(1,2,5,6,7);check(r.length===2&&r[0]===2&&r[1]===3&&a.join(",")==="1,5,6,7,4");
r=a.splice(-2);check(r.join(",")==="7,4"&&a.join(",")==="1,5,6");
r=a.splice();check(r.length===0&&a.length===3);
r=a.splice(0,undefined,9);check(r.length===0&&a.join(",")==="9,1,5,6");
r=a.splice(0);check(a.length===0&&r.join(",")==="9,1,5,6");
let b=[1,,3];r=b.splice(1,1);check(r.length===1&&!(0 in r)&&b.join(",")==="1,3");
print("AGENT4_SPLICE_DEPENDENCY_OK");
