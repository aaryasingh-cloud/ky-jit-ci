// Extract semantic checks from mixed V8 tests. The original native test must
// still pass every original optimization and semantic assertion. Only
// standalone, explicitly vendor-only contracts are omitted in the derivative.
const fs=require('fs'), readline=require('readline');
const acorn=require('/mnt/temp/jx-benchmark-matrix-20261126/tools/node_modules/acorn/dist/acorn.js');
const controls=new Map([
 ['PrepareFunctionForOptimization',[1]],['OptimizeFunctionOnNextCall',[1,2]],
 ['OptimizeMaglevOnNextCall',[1,2]],['NeverOptimizeFunction',[1]],
 ['DeoptimizeFunction',[1]],['DeoptimizeNow',[0]],['_DeoptimizeNow',[0]],
 ['OptimizeOsr',[0,1]],['CompileBaseline',[1]],['EnsureFeedbackVectorForFunction',[1]],
 ['ClearFunctionFeedback',[1]],['WaitForBackgroundOptimization',[0]]
]);
const privateChecks=new Set(['assertOptimized','assertUnoptimized','assertMaglevved','assertNotMaglevved']);
const vendorPredicates=new Set(['HaveSameMap','HasFastProperties','HasFastPackedElements','HasHoleyElements','HasDoubleElements','HasSmiElements','HasObjectElements','HasDictionaryElements','IsTurboFanFunction','IsMaglevved','IsBeingInterpreted','IsBaselineFunction','ArraySpeciesProtector','MapIteratorProtector','SetIteratorProtector','RegExpSpeciesProtector','PromiseSpeciesProtector','TypedArraySpeciesProtector','StringWrapperToPrimitiveProtector']);
const semantic=new Set('assertSame assertEquals assertTrue assertFalse assertThrows assertThrowsEquals assertArrayEquals assertNotSame assertNotEquals assertNull assertNotNull assertInstanceof assertDoesNotThrow assertEqualsDelta assertPropertiesEqual assertToStringEquals assertMatches assertUnreachable assertContains assertEarlyError assertThrowsAtRuntime'.split(' '));
const blocked=new Set('load loadRelativeToScript read readFile readbuffer evaluate evalcx newGlobal createRealm Realm d8 WScript quit exit gc gczeal gcparam oomTest $vm HermesInternal require setTimeout setInterval queueMicrotask drainJobQueue drainMicrotasks Worker importScripts document window navigator process WebAssembly Atomics SharedArrayBuffer Promise $DONE'.split(' '));
function project(s,id){
 const tokens=[...acorn.tokenizer(s,{ecmaVersion:'latest',allowHashBang:true})], masked=s.split(''), native=new Map();
 for(let i=0;i+2<tokens.length;i++){const [a,b,c]=tokens.slice(i,i+3);if(a.type.label==='%'&&b.type.label==='name'&&c.type.label==='('&&a.end===b.start){masked[a.start]='$';native.set(a.start,b.value);}}
 const ast=acorn.parse(masked.join(''),{ecmaVersion:'latest',sourceType:'script',allowHashBang:true});
 const count='__jx_site_'+id,pr='__jx_print_'+id,marker='JX_V8_SITES_'+id+' ';if(s.includes(count)||s.includes(pr)||s.includes(marker))throw Error('identifier collision');
 const replacements=[],edits=[],seen=new Set(),removed=[],sites=[];let reject=null;
 const pure=n=>n.type==='Identifier'||(n.type==='Literal'&&!n.regex);
 const raw=n=>s.slice(n.start,n.end);
 const stmt=(n,p)=>p?.type==='ExpressionStatement'&&p.expression===n;
 const strip=(n,args,kind,op)=>{replacements.push([n.start,n.end,args.length?'void ('+args.map(raw).join(', ')+')':'void 0']);removed.push({kind,op,start:n.start,end:n.end});};
 function visit(n,parent){if(!n||typeof n!=='object')return;if(Array.isArray(n)){n.forEach(x=>visit(x,parent));return;}if(!n.type||reject)return;
  if(n.type==='Identifier'&&(blocked.has(n.name)||privateChecks.has(n.name)||['isOptimized','isUnoptimized','isMaglevved','isTurboFanned','optimizationStatus','getOptimizationStatus'].includes(n.name))){reject='nonportable_reference:'+n.name;return;}
  if(n.async||n.type==='AwaitExpression'||n.type==='ImportExpression'){reject='async_or_dynamic_contract';return;}
  if(n.type==='CallExpression'&&n.callee.type==='Identifier'){
   const name=n.callee.name;
   if(native.has(n.callee.start)){
    const op=native.get(n.callee.start);seen.add(n.callee.start);
    if(!controls.get(op)?.includes(n.arguments.length)||!stmt(n,parent)||!n.arguments.every(pure)){reject='unsupported_native_contract:'+op;return;}
    strip(n,n.arguments,'control',op);return;
   }
   if(privateChecks.has(name)){
    if(!stmt(n,parent)||n.arguments.length<1||n.arguments.length>3||!n.arguments.every(pure)){reject='nonstandalone_optimization_assertion:'+name;return;}
    strip(n,n.arguments,'vendor_assertion',name);return;
   }
   if(semantic.has(name)){
    // Only a whole standalone assertion of private VM representation can
    // be separated. Never discard a compound/mixed semantic predicate.
    const a=n.arguments, priv=a.filter(x=>x.type==='CallExpression'&&x.callee.type==='Identifier'&&vendorPredicates.has(native.get(x.callee.start)));
    if(priv.length){
     const q=priv[0],op=native.get(q.callee.start);
     if(!stmt(n,parent)||priv.length!==1||!['assertTrue','assertFalse','assertEquals','assertSame'].includes(name)||!q.arguments.every(pure)||!a.filter(x=>x!==q).every(x=>x.type==='Literal'&&!x.regex)|| (['assertTrue','assertFalse'].includes(name)?a[0]!==q:a.length<2||a.slice(0,2).indexOf(q)<0)){reject='mixed_semantic_vendor_predicate:'+op;return;}
     seen.add(q.callee.start);strip(n,a.flatMap(x=>x===q?q.arguments:[x]),'vendor_assertion',name+':%'+op);return;
    }
    const i=sites.length;sites.push({name,start:n.start,end:n.end});edits.push([n.start,'(++'+count+'['+i+'], ('],[n.end,'))']);
   }
  }
  for(const k of Object.keys(n))if(k!=='start'&&k!=='end')visit(n[k],n);
 }
 visit(ast,null);
 if(reject||seen.size!==native.size||!removed.length||!sites.length)return {reason:reject||'no_asserted_semantic_derivative',removed,sites:sites.length};
 let plain=s;for(const [a,b,t] of replacements.slice().sort((a,b)=>b[0]-a[0]))plain=plain.slice(0,a)+t+plain.slice(b);
 if(/%\s*[A-Za-z_$][\w$]*\s*\(/.test(plain)||/\b(?:assertOptimized|assertUnoptimized|assertMaglevved|assertNotMaglevved)\b/.test(plain))return {reason:'remaining_vendor_reference_or_dynamic_source',removed,sites:sites.length};
 let start=ast.body[0]?.start||0;for(const st of ast.body){if(st.directive===undefined)break;start=st.end;}
 const all=[...replacements,...edits.map(([p,t])=>[p,p,t]),[start,start,'\n;var '+count+'=['+Array(sites.length).fill('0').join(',')+']; var '+pr+'=print;\n']];
 all.sort((a,b)=>b[0]-a[0]||b[1]-a[1]);let instr=s;for(const [a,b,t] of all)instr=instr.slice(0,a)+t+instr.slice(b);
 instr+='\n;'+pr+'("'+marker+'"+JSON.stringify('+count+'));\n';acorn.parse(plain,{ecmaVersion:'latest'});acorn.parse(instr,{ecmaVersion:'latest'});
 return {plain,instr,marker,sites,removed};
}
(async()=>{for await(const l of readline.createInterface({input:process.stdin,crlfDelay:Infinity})){let o=JSON.parse(l);try{console.log(JSON.stringify({path:o.path,...project(fs.readFileSync(o.path,'utf8'),o.id)}));}catch(e){console.log(JSON.stringify({path:o.path,reason:'parse_or_transform_error',detail:String(e)}));}}})();
