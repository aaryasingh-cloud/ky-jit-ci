function check(v,m){if(!v)throw new Error(m);}
let log=[];
function* g(){
  try {
    let x=(log.push("left"),1)+(yield 2);
    return x+(yield 3);
  } finally {log.push("finally");}
}
let it=g();
check(log.length===0,"lazy generator");
let a=it.next();
check(a.value===2&&!a.done&&log.join(",")==="left","first suspension");
a=it.next(4);
check(a.value===3&&!a.done,"second suspension");
a=it.next(5);
check(a.value===10&&a.done&&log.join(",")==="left,finally","nested result");
it=g();it.next();a=it.return(9);
check(a.done&&a.value===9&&log.join(",")==="left,finally,left,finally","abrupt unwinding");
function* delegated(){return 10+(yield* (function*(){yield 1;return 2;})());}
it=delegated();check(it.next().value===1,"nested delegation");a=it.next();check(a.done&&a.value===12,"delegation result");
let order=[];
let obj={get m(){order.push("get");return function(x,y){check(this===obj,"receiver");order.push("call");return x+y;}}};
async function f(){
  return obj.m((order.push("before"),await Promise.resolve(2)),1+await Promise.resolve(3));
}
let p=f();order.push("sync");
p.then(v=>{
 check(v===6,"nested await result");
 check(order.join(",")==="get,before,sync,call","evaluation order: "+order.join(","));
 print("REFERENCE_NESTED_SUSPEND_OK");
});
