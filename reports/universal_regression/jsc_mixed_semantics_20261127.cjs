// Only standalone shell optimization directives are separated from the
// semantic derivative. Native original execution remains a mandatory gate.
// Instrument each throw guard's true and false branch, not just a total.
const fs=require('fs'),rl=require('readline');
const acorn=require('/mnt/temp/jx-benchmark-matrix-20261126/tools/node_modules/acorn/dist/acorn.js');
const policy=new Map([['noInline',[0,1]],['noDFG',[1]],['noFTL',[1]],['neverInline',[1]],['optimizeNextInvocation',[1]],['trialInline',[1]],['ensureArrayStorage',[1]],['OSRExit',[0]]]);
const blocked=new Set('load loadRelativeToScript read readFile readbuffer evaluate evalcx newGlobal createGlobalObject createRealm Realm createIsHTMLDDA d8 WScript quit exit gc edenGC fullGC gczeal gcparam oomTest require setTimeout setInterval queueMicrotask drainJobQueue Worker importScripts document window navigator process WebAssembly Atomics SharedArrayBuffer HermesInternal isFinalTier fiatInt52 valueAsRawBits isInt32 isLatin1 getBuildConfiguration registerModule parseModule saveStack newString newRope serialize deserialize getSelfHostedValue'.split(' '));
function transform(s,id,loop){
 const ast=acorn.parse(s,{ecmaVersion:'latest',sourceType:'script',allowHashBang:true});
 const count='__jx_guard_'+id,pr='__jx_print_'+id,fmt='__jx_json_'+id,marker='JX_GUARD_SITES_'+id+' ';
 if([count,pr,fmt,marker].some(x=>s.includes(x)))throw Error('identifier collision');
 const edits=[],changes=[],sites=[],removed=[];let reject=null,drain=false,async=false;
 const pure=n=>n.type==='Identifier'||(n.type==='Literal'&&!n.regex);
 const raw=n=>s.slice(n.start,n.end);
 const throws=n=>n&&(n.type==='ThrowStatement'||(n.type==='BlockStatement'&&n.body.some(x=>x.type==='ThrowStatement')));
 const loopRead=(n,p)=>p&&(['BinaryExpression','LogicalExpression','UnaryExpression','ConditionalExpression','ArrayExpression','ReturnStatement','ThrowStatement'].includes(p.type)||(p.type==='VariableDeclarator'&&p.init===n)||(p.type==='CallExpression'&&p.arguments.includes(n))||(p.type==='AssignmentExpression'&&p.right===n)||(['IfStatement','ForStatement','WhileStatement','DoWhileStatement'].includes(p.type)&&p.test===n)||(p.type==='MemberExpression'&&p.computed&&p.property===n));
 function visit(n,p){if(!n||typeof n!=='object')return;if(Array.isArray(n)){n.forEach(x=>visit(x,p));return;}if(!n.type||reject)return;
  if(n.type==='ImportExpression'){reject='dynamic_import';return;}
  if(n.async||n.type==='AwaitExpression'||n.type==='Identifier'&&n.name==='Promise')async=true;
  if(n.type==='CallExpression'){
   let name=n.callee.type==='Identifier'?n.callee.name:null;
   if(n.callee.type==='MemberExpression'&&!n.callee.computed&&n.callee.object.name==='$vm'&&['ensureArrayStorage','trialInline'].includes(n.callee.property.name))name='$vm.'+n.callee.property.name;
   const arity=policy.get(name)||(name==='$vm.ensureArrayStorage'||name==='$vm.trialInline'?[1]:null);
   if(arity){
    if(p?.type!=='ExpressionStatement'||p.expression!==n||!arity.includes(n.arguments.length)||!n.arguments.every(pure)||n.arguments.some(a=>a.type==='Identifier'&&(a.name==='testLoopCount'||blocked.has(a.name)))){reject='nonstandalone_or_impure_policy:'+name;return;}
    changes.push([n.start,n.end,n.arguments.length?'void ('+n.arguments.map(raw).join(', ')+')':'void 0']);removed.push({kind:'vendor_control',name,start:n.start,end:n.end});return;
   }
   if(name==='drainMicrotasks')drain=true;
  }
  if(n.type==='Identifier'){
   if(n.name==='testLoopCount'){
    if(!loopRead(n,p)){reject='nonread_testLoopCount';return;}
    changes.push([n.start,n.end,String(loop)]);removed.push({kind:'native_loop_count',name:'testLoopCount',start:n.start,end:n.end,value:loop});return;
   }
   if(blocked.has(n.name)||policy.has(n.name)||n.name==='$vm'){reject='unhandled_vendor_reference:'+n.name;return;}
  }
  if(n.type==='IfStatement'&&(throws(n.consequent)||throws(n.alternate))){
   const i=sites.length;sites.push({start:n.test.start,end:n.test.end});
   edits.push([n.test.start,'(('],[n.test.end,') ? (++'+count+'['+i+'][1],true) : (++'+count+'['+i+'][0],false))']);
  }
  for(const k of Object.keys(n))if(k!=='start'&&k!=='end')visit(n[k],n);
 }
 visit(ast,null);if(reject||!sites.length||async&&!drain)return {reason:reject||(!sites.length?'no_throw_guard':'async_without_explicit_drain'),sites:sites.length,removed};
 let plain=s;for(const [a,b,t] of changes.slice().sort((a,b)=>b[0]-a[0]))plain=plain.slice(0,a)+t+plain.slice(b);
 // Do not translate dynamic strings containing private shell APIs.
 if(/\b(?:noInline|noDFG|noFTL|neverInline|optimizeNextInvocation|trialInline|ensureArrayStorage|OSRExit|testLoopCount)\b/.test(plain.replace(/^\s*\/\/.*$/gm,'')))return {reason:'remaining_private_policy_reference'};
 let start=ast.body[0]?.start||0;for(const st of ast.body){if(st.directive===undefined)break;start=st.end;}
 let all=[...changes,...edits.map(([p,t])=>[p,p,t]),[start,start,'\n;var '+count+'=['+Array(sites.length).fill('[0,0]').join(',')+']; var '+pr+'=print, '+fmt+'=JSON.stringify;\n']];
 all.sort((a,b)=>b[0]-a[0]||b[1]-a[1]);let instr=s;for(const [a,b,t] of all)instr=instr.slice(0,a)+t+instr.slice(b);
 instr+='\n;'+pr+'("'+marker+'"+'+fmt+'('+count+'));\n';acorn.parse(plain,{ecmaVersion:'latest'});acorn.parse(instr,{ecmaVersion:'latest'});
 return {plain,instr,marker,sites,removed,drain};
}
(async()=>{for await(const l of rl.createInterface({input:process.stdin,crlfDelay:Infinity})){let o=JSON.parse(l);try{console.log(JSON.stringify({path:o.path,...transform(fs.readFileSync(o.path,'utf8'),o.id,o.loop)}));}catch(e){console.log(JSON.stringify({path:o.path,reason:'parse_or_transform_error',detail:String(e)}));}}})();
