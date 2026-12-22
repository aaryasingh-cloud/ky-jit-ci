// Parse-only instrumentation. Original checks remain intact; count actual
// predicate evaluations rather than assuming successful process exit is proof.
const fs=require('fs');
const acorn=require('/mnt/temp/jx-benchmark-matrix-20261126/tools/node_modules/acorn/dist/acorn.js');
const readline=require('readline');
function transform(source,id){
 const count='__jx_check_'+id, out='__jx_print_'+id, marker='JX_CHECKS_'+id+' ';
 if(source.includes(count)||source.includes(out)||source.includes(marker))throw Error('identifier collision');
 const ast=acorn.parse(source,{ecmaVersion:'latest',sourceType:'script',allowHashBang:true});
 const edits=[];let guards=0;
 function walk(n){if(!n||typeof n!=='object')return;if(Array.isArray(n)){n.forEach(walk);return;}
  if(n.type==='IfStatement'){
   const c=n.consequent,a=n.alternate;
   const throws=x=>x&&(x.type==='ThrowStatement'||(x.type==='BlockStatement'&&x.body.length===1&&x.body[0].type==='ThrowStatement'));
   if(throws(c)||throws(a)){edits.push([n.test.start,'(++'+count+', ('],[n.test.end,'))']);guards++;}
  }
  for(const k of Object.keys(n))if(k!=='start'&&k!=='end')walk(n[k]);
 }
 walk(ast);if(!guards)return {guards:0};
 // Keep the original directive prologue and any hashbang untouched.
 let start=ast.body[0]?.start||0;for(const st of ast.body){if(st.directive===undefined)break;start=st.end;}
 edits.push([start,'\n;var '+count+'=0; var '+out+'=print;\n']);
 edits.sort((a,b)=>b[0]-a[0]);for(const [pos,s] of edits)source=source.slice(0,pos)+s+source.slice(pos);
 return {guards,source:source+'\n;'+out+'("'+marker+'"+'+count+');\n',marker};
}
(async()=>{for await(const l of readline.createInterface({input:process.stdin,crlfDelay:Infinity})){let o=JSON.parse(l);try{console.log(JSON.stringify({path:o.path,...transform(fs.readFileSync(o.path,'utf8'),o.id)}));}catch(e){console.log(JSON.stringify({path:o.path,error:String(e)}));}}})();
