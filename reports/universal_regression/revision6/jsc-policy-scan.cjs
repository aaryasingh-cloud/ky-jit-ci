// Require direct calls to JSC optimization-policy setters, not reflective
// reads, reassignments or tests of the helper's identity. No guest evaluation.
const fs=require('node:fs'),readline=require('node:readline');
const acorn=require('/mnt/temp/jx-benchmark-matrix-20261126/tools/node_modules/acorn/dist/acorn.js');
const setters=new Set(['noInline','noDFG','noFTL']);
function check(p){
 let ast=acorn.parse(fs.readFileSync(p,'utf8'),{ecmaVersion:'latest',sourceType:'script'});
 const stack=[[ast,null,'']];
 const calls={};
 while(stack.length){
  const [n,parent,key]=stack.pop();
  if(!n||typeof n!=='object')continue;
  if(Array.isArray(n)){for(const x of n)stack.push([x,parent,key]);continue;}
  if(n.type==='Identifier'){
   if(setters.has(n.name)){
    if(parent?.type!=='CallExpression'||key!=='callee')return false;
    calls[n.name]=(calls[n.name]||0)+1;
   }
   if(n.name==='testLoopCount'){
    if(!parent||['AssignmentExpression','UpdateExpression','VariableDeclarator','FunctionDeclaration','FunctionExpression','ArrowFunctionExpression','Property','MemberExpression','UnaryExpression','LabeledStatement','ForInStatement','ForOfStatement'].includes(parent.type))return false;
   }
   if(['globalThis','eval','Function','arguments','this','Reflect','Proxy'].includes(n.name))return false;
  }
  // Reject reflective/dynamic observation of the injected names.
  if(n.type==='Literal'&&typeof n.value==='string'&&/\b(?:noInline|noDFG|noFTL|testLoopCount)\b/.test(n.value))return false;
  if(n.type==='ThisExpression')return false;
  for(const k of Object.keys(n))if(k!=='start'&&k!=='end'&&typeof n[k]==='object'&&n[k]!==null)stack.push([n[k],n,k]);
 }
 return true;
}
(async()=>{for await(const l of readline.createInterface({input:process.stdin,crlfDelay:Infinity})){const p=JSON.parse(l);let ok=false;try{ok=check(p)}catch{}console.log(JSON.stringify({path:p,ok}));}})();
