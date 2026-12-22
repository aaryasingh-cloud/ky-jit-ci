function eq(a,b){if(a!==b)throw Error("expected "+b+" got "+a);}
let calls=[];
let ordinary={set x(v){calls.push("set");},get x(){calls.push("get");return 7;},set y(v){calls.push("y");}};
eq(ordinary.x,7);eq(ordinary.y,undefined);eq(calls.join(","),"get");
let obj={constructor:function(){}};let ix=0, log=[];
let fake={set lastIndex(v){log.push(v);ix=v;},get lastIndex(){return ix;},exec(){ix++;return ["a"];}};
obj.constructor[Symbol.species]=function(){return fake;};
eq(RegExp.prototype[Symbol.split].call(obj,"abcd").join("|"),"||||");
eq(log.join(","),"0,1,2,3");
let a="😀".split(/(?:)/);eq(a.length,2);eq(a[0].charCodeAt(0),0xd83d);eq(a[1].charCodeAt(0),0xde00);
eq("😀".split(/(?:)/u).length,1);
let b="a\ud800b".split(/b/);eq(b[0].charCodeAt(1),0xd800);
print("REFERENCE_REGEXP_SPLIT_UTF16_OK");
