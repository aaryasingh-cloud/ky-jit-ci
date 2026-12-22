const fs=require('fs'),rl=require('readline'),crypto=require('crypto');
const acorn=require('/mnt/temp/jx-benchmark-matrix-20261126/tools/node_modules/acorn/dist/acorn.js');
const groups={
 v8_private:'assertOptimized assertUnoptimized assertMaglevved assertNotMaglevved assertTurbofan isOptimized isUnoptimized isMaglevved isTurboFanned isNeverOptimize isNeverOptimizeLiteMode isLazy isInterpreted isBaseline isOptimizedFunction isTurboFanFunction willBeMaglevved willBeTurbofanned optimizationStatus getOptimizationStatus V8OptimizationStatus Sandbox'.split(' '),
 jsc_private:'noInline neverInline noDFG noFTL optimizeNextInvocation trialInline OSRExit testLoopCount $vm isFinalTier fiatInt52 isInt32 isLatin1 edenGC fullGC'.split(' '),
 sm_private:'gczeal gcparam oomTest oomAfterAllocations oomAtAllocation resetOOMFailure setJitCompilerOption getJitCompilerOptions inIon inJit bailout bailoutAfter setIonCheckGraphCoherency enableGeckoProfiling disableGeckoProfiling disassemble getSelfHostedValue shapeOf isNurseryAllocated minorgc majorGC getBuildConfiguration'.split(' '),
 private_other:'HermesInternal hermesInternal'.split(' '),
 vendor_shell:'d8 Realm WScript newGlobal createRealm createGlobalObject createIsHTMLDDA evalcx evaluate load loadRelativeToScript read readFile readbuffer readRelativeToScript snarf libdir scriptdir gc drainJobQueue drainMicrotasks detachArrayBuffer parseModule registerModule moduleLink moduleEvaluate Debugger quit exit __loadScript scriptArgs'.split(' '),
 environment:'WebAssembly Worker importScripts document window navigator process require setTimeout setInterval queueMicrotask performance'.split(' '),
 harness:'assertEq assertEqArray assertDeepEq assertThrowsInstanceOf reportCompare reportMatch printBugNumber printStatus inSection shouldBe shouldThrow print console'.split(' ')
};
function scan(o){
 let b=fs.readFileSync(o.path),s=b.toString('utf8'),hash=crypto.createHash('sha256').update(b).digest('hex');
 if(hash!==o.source_sha256)throw Error('source hash mismatch '+o.path);
 let tokens=[],lexerr=null;
 try {let t=acorn.tokenizer(s,{ecmaVersion:'latest',allowHashBang:true});for(;;){let x=t.getToken();if(x.type.label==='eof')break;tokens.push(x);}} catch(e){lexerr=String(e);}
 let ids=new Set(), intrinsics=new Set(), dyn=new Set(), importSpec=new Set();
 for(let i=0;i<tokens.length;i++){let t=tokens[i],n=tokens[i+1],n2=tokens[i+2];
  if(t.type.label==='name')ids.add(t.value);
  // A contiguous percent-name-call with prefix expression context is a V8
  // intrinsic candidate; ordinary infix remainder is not counted here.
  if(t.type.label==='%'&&n?.type.label==='name'&&n2?.type.label==='('&&t.end===n.start){
   let p=tokens[i-1];let label=p?.type.label;
   if(!p||!['name','num','string','regexp',')',']','++/--','this','true','false','null'].includes(label))intrinsics.add(n.value);
  }
  if(t.type.label==='string'&&typeof t.value==='string'&&/%\s*[A-Za-z_$][\w$]*\s*\(/.test(t.value))dyn.add('intrinsic_in_string');
  if(t.type.label==='string'&&typeof t.value==='string'&&(/^(std|os|bjson|qjs)$/.test(t.value)||/\.(so|dll|dylib)$/.test(t.value))&&(tokens[i-1]?.type.label==='name'&&tokens[i-1]?.value==='from'||tokens[i-1]?.type.label==='import'||tokens[i-2]?.type.label==='import'))importSpec.add(t.value);
 }
 let signals={};for(let [g,ns] of Object.entries(groups)){let a=ns.filter(n=>ids.has(n));if(a.length)signals[g]=a;}
 if(intrinsics.size)signals.v8_intrinsics=[...intrinsics].sort();
 if(dyn.size)signals.dynamic_native=[...dyn];
 if(importSpec.size)signals.native_modules=[...importSpec];
 return {suite:o.suite,file:o.file,source_sha256:hash,signals,lex_error:lexerr};
}
(async()=>{for await(const l of rl.createInterface({input:process.stdin,crlfDelay:Infinity})){let o=JSON.parse(l);try{console.log(JSON.stringify(scan(o)));}catch(e){console.error(o.path,String(e));process.exitCode=1;}}})();
