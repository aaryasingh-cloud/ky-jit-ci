function check(v,m){if(!v)throw new Error(m);}
async function* generator(){}
let p=Object.getPrototypeOf(Object.getPrototypeOf(generator.prototype));
let f=p[Symbol.asyncDispose];
check(typeof f==="function"&&f.name==="[Symbol.asyncDispose]"&&f.length===0,"metadata");
let d=Object.getOwnPropertyDescriptor(p,Symbol.asyncDispose);
check(d.value===f&&d.writable&&!d.enumerable&&d.configurable,"descriptor");
let a=Object.create(p), log=[];
a.return=function(){check(this===a&&arguments.length===0,"return invocation");log.push("return");return Promise.resolve(19)};
let done=f.call(a);
check(log.join(",")==="return"&&done instanceof Promise,"synchronous return lookup, async promise");
done.then(v=>{check(v===undefined,"discard return result");log.push("done")});
let err={};
let b=Object.create(p);
Object.defineProperty(b,"return",{get(){throw err}});
f.call(b).then(()=>{throw Error("must reject")},e=>{check(e===err,"getter rejection identity");log.push("rejected")});
Promise.all([done,f.call({})]).then(()=>{check(log.includes("done")&&log.includes("rejected"),"settled");print("REFERENCE_ASYNC_ITERATOR_DISPOSE_OK")});
