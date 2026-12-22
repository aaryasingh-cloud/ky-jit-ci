// Parse only, never evaluate guest sources. Use real lexical/AST structure,
// not substring matching of "exported", comments, or unrelated property names.
const fs=require('node:fs'), readline=require('node:readline');
const acorn=require('/mnt/temp/jx-benchmark-matrix-20261126/tools/node_modules/acorn/dist/acorn.js');
const host=new Set('load loadRelativeToScript read readFile readbuffer evaluate evalcx newGlobal createRealm Realm d8 WScript quit exit gc gczeal gcparam oomTest assertEqArray assertDeepEq reportCompare reportMatch printBugNumber printStatus inSection noInline neverInline noDFG noFTL optimizeNextInvocation testLoopCount $vm HermesInternal hermesInternal require setTimeout setInterval queueMicrotask drainJobQueue drainMicrotasks Worker importScripts document window navigator process console WebAssembly Atomics SharedArrayBuffer libdir scriptdir platform setJitCompilerOption inIon inJit bailout enableGeckoProfiling disassemble'.split(' '));
const nonDet=new Set(['Math.random','Date.now','performance.now','Temporal.Now']);
function scan(p){
 const text=fs.readFileSync(p,'utf8');let ast,goal='script',err;
 try{ast=acorn.parse(text,{ecmaVersion:'latest',sourceType:'script',allowHashBang:true});}
 catch(e){err=e.message;try{ast=acorn.parse(text,{ecmaVersion:'latest',sourceType:'module',allowHashBang:true});goal='module';}catch(e){return {goal:'unknown',parse_error:err,module_parse_error:e.message};}}
 let hosts=new Set(),asserts=new Set(),async=false,dynamic=false,nd=false,throwing=false,printing=false,evalCode=false,nodes=0;
 const stack=[ast];
 while(stack.length){
  const n=stack.pop();if(!n||typeof n!=='object')continue;
  if(Array.isArray(n)){stack.push(...n);continue;}
  if(!n.type)continue;
  nodes++;
  if(n.type==='Identifier'){
   if(host.has(n.name))hosts.add(n.name);
   if(n.name==='Promise'||n.name==='$DONE')async=true;
   if(n.name==='eval'||n.name==='Function')evalCode=true;
  }
  if(n.async||n.type==='AwaitExpression')async=true;
  if(n.type==='ImportExpression')dynamic=true;
  if(n.type==='ThrowStatement')throwing=true;
  if(n.type==='CallExpression'){
   const c=n.callee;
   if(c?.type==='Identifier'){
    if(/^(assert\w*|shouldBe\w*|shouldThrow\w*|reportCompare|reportMatch)$/.test(c.name))asserts.add(c.name);
    if(c.name==='print')printing=true;
   }
   if(c?.type==='MemberExpression'){
    if(c.property?.name==='then')async=true;
    if(nonDet.has(c.object?.name+'.'+c.property?.name))nd=true;
   }
  }
  for(const k of Object.keys(n))if(k!=='start'&&k!=='end'&&k!=='loc'&&typeof n[k]==='object'&&n[k]!==null)stack.push(n[k]);
 }
 return {goal,hosts:[...hosts].sort(),asserts:[...asserts].sort(),async,dynamic,nondeterministic:nd,throwing,printing,evalCode,nodes};
}
(async()=>{for await(const line of readline.createInterface({input:process.stdin,crlfDelay:Infinity})){try{const p=JSON.parse(line);console.log(JSON.stringify({path:p,...scan(p)}));}catch(e){console.log(JSON.stringify({error:String(e),line}));}}})();
