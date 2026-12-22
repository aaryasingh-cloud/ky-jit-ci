// Preserve all semantic assertions. Only remove explicitly enumerated
// optimization commands used as standalone statements, never predicates.
const fs=require('fs'),readline=require('readline');
const acorn=require('/mnt/temp/jx-benchmark-matrix-20261126/tools/node_modules/acorn/dist/acorn.js');
const arity=new Map([['PrepareFunctionForOptimization',1],['OptimizeFunctionOnNextCall',1],['OptimizeMaglevOnNextCall',1],['NeverOptimizeFunction',1],['DeoptimizeFunction',1],['DeoptimizeNow',0],['OptimizeOsr',0],['CompileBaseline',1],['EnsureFeedbackVectorForFunction',1],['ClearFunctionFeedback',1]]);
const assertions=new Set('assertSame assertEquals assertTrue assertFalse assertThrows assertArrayEquals assertNotSame assertNotEquals assertNull assertNotNull assertInstanceof assertDoesNotThrow assertEqualsDelta assertPropertiesEqual assertToStringEquals assertMatches assertUnreachable'.split(' '));
function project(s,id){
 const tokens=[...acorn.tokenizer(s,{ecmaVersion:'latest',allowHashBang:true})];const masked=s.split('');const native=new Map();
 for(let i=0;i+2<tokens.length;i++){
  const [a,b,c]=tokens.slice(i,i+3);if(a.type.label==='%'&&b.type.label==='name'&&c.type.label==='('&&a.end===b.start){masked[a.start]='$';native.set(a.start,b.value);}
 }
 const ast=acorn.parse(masked.join(''),{ecmaVersion:'latest',sourceType:'script',allowHashBang:true});const count='__jx_check_'+id,pr='__jx_print_'+id,marker='JX_V8_CHECKS_'+id+' ';if(s.includes(count)||s.includes(pr)||s.includes(marker))throw Error('identifier collision');
 const replacements=[],edits=[],seen=new Set(),removed=[];let checks=0;let reject=null;const blocked=new Set('load loadRelativeToScript read readFile readbuffer evaluate evalcx newGlobal createRealm Realm d8 WScript quit exit gc gczeal gcparam oomTest $vm HermesInternal require setTimeout setInterval queueMicrotask drainJobQueue drainMicrotasks Worker importScripts document window navigator process WebAssembly Atomics SharedArrayBuffer Promise $DONE'.split(' '));
 function visit(n,parent){if(!n||typeof n!=='object')return;if(Array.isArray(n)){n.forEach(x=>visit(x,parent));return;}if(!n.type)return;
  if(n.type==='Identifier'&&blocked.has(n.name))reject='nonportable_host:'+n.name;
  if(n.async||n.type==='AwaitExpression'||n.type==='ImportExpression')reject='async_or_dynamic_contract';
  if(n.type==='Identifier'&&['assertOptimized','assertUnoptimized','assertMaglevved','assertTurbofan','isOptimized','isUnoptimized','isMaglevved','isTurboFanned','optimizationStatus','getOptimizationStatus'].includes(n.name))reject='optimization_assertion';
  if(n.type==='CallExpression'&&n.callee.type==='Identifier'){
   const name=n.callee.name;if(native.has(n.callee.start)){
    const op=native.get(n.callee.start);seen.add(n.callee.start);
    if(!arity.has(op)||arity.get(op)!==n.arguments.length||parent?.type!=='ExpressionStatement'||parent.expression!==n||n.arguments.some(a=>a.type!=='Identifier')){reject='unsupported_native_contract:'+op;return;}
    // Preserve identifier lookup (including TDZ/ReferenceError) and
    // leave the statement in place; remove only the optimization action.
    replacements.push([n.start,n.end,n.arguments.length?'void ('+s.slice(n.arguments[0].start,n.arguments[0].end)+')':'void 0']);removed.push(op);
   }else if(assertions.has(name)){edits.push([n.start,'(++'+count+', ('],[n.end,'))']);checks++;}
  }
  for(const k of Object.keys(n))if(k!=='start'&&k!=='end')visit(n[k],n);
 }
 visit(ast,null);if(reject||seen.size!==native.size||!removed.length||!checks)return {reason:reject||'no_portable_asserted_projection',removed,checks};
 // A percent inside a string may represent dynamic native code: retain it
 // only if it is not present in the transformed source (conservative).
 let plain=s;for(const [a,b,t] of replacements.slice().sort((a,b)=>b[0]-a[0]))plain=plain.slice(0,a)+t+plain.slice(b);
 if(/%\s*[A-Za-z_$][\w$]*\s*\(/.test(plain))return {reason:'remaining_native_syntax_or_dynamic_code',removed,checks};
 let start=ast.body[0]?.start||0;for(const st of ast.body){if(st.directive===undefined)break;start=st.end;}
 const all=[...replacements,...edits.map(([p,t])=>[p,p,t]),[start,start,'\n;var '+count+'=0; var '+pr+'=print;\n']];all.sort((a,b)=>b[0]-a[0]||b[1]-a[1]);let instr=s;for(const [a,b,t] of all)instr=instr.slice(0,a)+t+instr.slice(b);
 instr+='\n;'+pr+'("'+marker+'"+'+count+');\n';acorn.parse(plain,{ecmaVersion:'latest'});acorn.parse(instr,{ecmaVersion:'latest'});return {plain,instr,marker,checks,removed};
}
(async()=>{for await(const l of readline.createInterface({input:process.stdin,crlfDelay:Infinity})){let o=JSON.parse(l);try{console.log(JSON.stringify({path:o.path,...project(fs.readFileSync(o.path,'utf8'),o.id)}));}catch(e){console.log(JSON.stringify({path:o.path,reason:'parse_or_transform_error',detail:String(e)}));}}})();
