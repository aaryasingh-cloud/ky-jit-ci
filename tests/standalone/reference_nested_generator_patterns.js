function eq(a,b){if(!Object.is(a,b))throw Error("expected "+String(b)+" got "+String(a));}
let x={},v=[[22]],calls=0;
function* a(){let result;result=[[x[yield 5]]] = v;eq(result,v);}
let i=a();eq(i.next().value,5);eq(x.prop,undefined);eq(i.next("prop").done,true);eq(x.prop,22);
function* b(){let result;let vals={x:{a:86}};result={x:{a:x[yield 6]}}=vals;eq(result,vals);}
i=b();eq(i.next().value,6);eq(i.next("nested").done,true);eq(x.nested,86);
function* c(){let result;let vals={};result={x: x.foo=1+(yield 7)}=vals;eq(result,vals);}
i=c();eq(i.next().value,7);eq(i.next(9).done,true);eq(x.foo,10);
function* d(){for ({x:x[yield 8]} of [{x:23}]){calls++;yield x.forof;}}
i=d();eq(i.next().value,8);eq(i.next("forof").value,23);eq(i.next().done,true);eq(calls,1);
let order=[];
function iterable(label,value){return {[Symbol.iterator](){return this;},next(){order.push(label+" next");return {value,done:false};},return(){order.push(label+" close");return {};}};}
let inner=iterable("inner",100),outer=iterable("outer",inner);
function* e(){[[x[yield 42]]]=outer;}
i=e();eq(i.next().value,42);eq(order.join(","),"outer next");eq(i.return(17).value,17);eq(order.join(","),"outer next,inner close,outer close");
let poison=Error("poison");order=[];
inner={[Symbol.iterator](){return this;},next(){throw poison;},return(){order.push("inner close");return {};}};
outer=iterable("outer",inner);function* f(){[[x[yield 43]]]=outer;}
i=f();eq(i.next().value,43);try{i.next("key");throw Error("missing error");}catch(e){eq(e,poison);}eq(order.join(","),"outer next,outer close");
function* g(){let result;let vals=[86];result=[...[x[yield 44]]]=vals;eq(result,vals);}
i=g();eq(i.next().value,44);eq(i.next("rest").done,true);eq(x.rest,86);
function* h(){let result;let vals={a:9,b:8};result={[(yield 45)]:x.prop,...x.other}=vals;eq(result,vals);}
i=h();eq(i.next().value,45);eq(i.next("a").done,true);eq(x.prop,9);eq(x.other.b,8);eq(Object.hasOwn(x.other,"a"),false);
print("REFERENCE_NESTED_GENERATOR_PATTERNS_OK");
