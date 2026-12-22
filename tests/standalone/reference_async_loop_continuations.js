function eq(a,b){if(!Object.is(a,b))throw Error("expected "+String(b)+" got "+String(a));}
async function run(){
 let log=[],fns=[];
 for(let i=await 0;await (i<5);i=await(i+1)){
   fns.push(()=>i);
   if(i===1){await 0;continue;}
   if(i===4)break;
   log.push(await i);
 }
 eq(log.join(","),"0,2,3");eq(fns.map(f=>f()).join(","),"0,1,2,3,4");
 let j=0;while(await(j<3)){j++;await 0;}eq(j,3);
 do{await 0;j--;}while(await(j>0));eq(j,0);
 let [a,b]=await [1,2];var {c}=await {c:3};eq(a+b+c,6);
 outer:for(let k=0;k<3;k++){
   for(let q=0;q<3;q++){await 0;if(q===0)continue outer;throw Error("unreachable");}
 }
 let caught=false;try{for(let k=0;await Promise.reject("stop");k++){}}
 catch(e){eq(e,"stop");caught=true;}eq(caught,true);
 async function* gen(){for(let k=0;k<3;k++){yield k;await 0;}for(const n of [4,5])yield n;}
 let it=gen(),r=[];for(let k=0;k<6;k++)r.push(await it.next());
 eq(r.slice(0,5).map(x=>x.value).join(","),"0,1,2,4,5");eq(r[5].done,true);eq(new Set(r).size,6);
 let order=[];let p=(async()=>{for(let k=0;k<2;k++){order.push("a");await 0;}})();
 order.push("b");await Promise.resolve().then(()=>order.push("c"));await p;eq(order.join(","),"a,b,a,c");
 print("REFERENCE_ASYNC_LOOP_CONTINUATIONS_OK");
}
run().catch(e=>{throw e;});

async function resourceChecks(){
 let log=[],release;
 let gate=new Promise(r=>release=r);
 async function f(){
   using a={ [Symbol.dispose](){log.push("sync");} };
   await using b={ async [Symbol.asyncDispose](){log.push("start");await gate;log.push("end");} };
   await using empty=null;
   log.push("body");
   return 17;
 }
 let p=f();eq(log.join(","),"body,start");
 release();eq(await p,17);eq(log.join(","),"body,start,end,sync");
 let order=[];
 async function nullScope(){ {await using a=null;await using b=undefined;order.push("inside");}order.push("outside"); }
 let q=nullScope();order.push("caller");await q;eq(order.join(","),"inside,caller,outside");
 const e1=Error("a"),e2=Error("b"),e3=Error("body");
 try{
   await using a={async [Symbol.asyncDispose](){throw e1;}};
   await using b={[Symbol.dispose](){throw e2;}};
   throw e3;
 }catch(e){eq(e instanceof SuppressedError,true);eq(e.error,e1);eq(e.suppressed.error,e2);eq(e.suppressed.suppressed,e3);}
 let pending=new Promise(()=>{});
 async function fallback(){await using r={[Symbol.dispose](){return pending;}};return 9;}
 eq(await fallback(),9);
 print("REFERENCE_ASYNC_SCOPE_DISPOSAL_OK");
}
resourceChecks().catch(e=>{throw e;});
