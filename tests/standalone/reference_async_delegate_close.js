function eq(a,b){if(!Object.is(a,b))throw Error("expected "+String(b)+" got "+String(a));}
async function test(){
 let reason=Error("rejected"),closed=0;
 let source={[Symbol.iterator](){return this;},next(){return {value:Promise.reject(reason),done:false};},return(){closed++;throw Error("ignored");}};
 async function* wrap(s){yield* s;}
 try{await wrap(source).next();throw Error("missing rejection");}catch(e){eq(e,reason);}eq(closed,1);
 let poison=Error("poison"),count=0;
 let s={[Symbol.iterator](){return this;},next(){return {value:1,done:false};},get return(){count++;throw poison;}};
 let it=wrap(s);eq((await it.next()).value,1);try{await it.throw();throw Error("missing rejection");}catch(e){eq(e,poison);}eq(count,1);
 eq((await it.next()).done,true);
 let p=Promise.resolve(5);Object.defineProperty(p,"constructor",{get(){throw poison;}});
 let q={[Symbol.iterator](){return this;},next(){return {value:p,done:false};},return(){count++;return {};}};
 try{await wrap(q).next();throw Error("missing rejection");}catch(e){eq(e,poison);}eq(count,2);
 let t={[Symbol.iterator](){return this;},next(){return {value:1,done:false};},throw(){return {value:Promise.reject(reason),done:false};},return(){count++;return {};}};
 let u=wrap(t);await u.next();try{await u.throw();throw Error("missing rejection");}catch(e){eq(e,reason);}eq(count,3);
 async function probe(setup){let events=[],stack=new AsyncDisposableStack();setup(stack);
 let a=stack.disposeAsync().then(()=>events.push("D"));
 let b=Promise.resolve().then(()=>events.push("1")).then(()=>events.push("2")).then(()=>events.push("3"));
 await a;await b;return events.join("");}
 let one=await probe(s=>s.use(null));eq(one,await probe(s=>{s.use(null);s.use(undefined);s.use(null);}));
 eq(one==await probe(s=>{}),false);
 let real=await probe(s=>s.use({[Symbol.asyncDispose](){}}));
 eq(real,await probe(s=>{s.use(null);s.use({[Symbol.asyncDispose](){}});s.use(undefined);}));
 print("REFERENCE_ASYNC_DELEGATE_CLOSE_OK");
}
test().catch(e=>{throw e;});
