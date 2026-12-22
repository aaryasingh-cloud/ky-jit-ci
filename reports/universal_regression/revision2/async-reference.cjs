// Independent Node VM adapter for pinned Test262 Script/Module Records.
// The guest cannot confer a pass by printing a completion string.
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const spec=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const report={protocol:1,phase:'parse',outcome:'incomplete',type:null,typed:false,done:0,doneFailure:0,unsupported:[],unhandled:[],assertionsEntered:0,assertionsReturned:0,assertionsThrew:0};
const isNativeError=require('node:util').types.isNativeError;
const errors=['Error','TypeError','RangeError','ReferenceError','SyntaxError','EvalError','URIError','AggregateError','Test262Error','SuppressedError'];
const c=vm.createContext({});const known=new Map();
function capture(name,obj){if(typeof obj==='function'&&obj.prototype)known.set(obj.prototype,name);}
for(const n of errors){capture(n,globalThis[n]);capture(n,vm.runInContext('globalThis['+JSON.stringify(n)+']',c));}
function unsupported(name){report.unsupported.push(name);throw Error('unsupported host: '+name);}
const host={global:vm.runInContext('globalThis',c),evalScript(s){return new vm.Script(String(s)).runInContext(c)},detachArrayBuffer(b){structuredClone(b,{transfer:[b]})},createRealm(){unsupported('createRealm')},gc(){unsupported('gc')},agent:new Proxy({},{get(){return()=>unsupported('agent')}})};
Object.defineProperties(c,{print:{value(){},writable:true,configurable:true},$262:{value:host,writable:true,configurable:true}});
let doneCaptured=false;
const unhandled=new Map();
process.on('unhandledRejection',(e,p)=>unhandled.set(p,String(e)));
process.on('rejectionHandled',p=>unhandled.delete(p));
process.on('uncaughtException',e=>report.unhandled.push(String(e)));
const modules=new Map();
function confined(p){p=path.resolve(p);let rel=path.relative(spec.root,p);if(rel.startsWith('..'+path.sep)||rel==='..'||path.isAbsolute(rel))return unsupported('module outside suite');return p;}
function makeModule(p,code){p=confined(p);if(modules.has(p))return modules.get(p);const m=new vm.SourceTextModule(code??fs.readFileSync(p,'utf8'),{context:c,identifier:p,initializeImportMeta(meta){meta.url=require('node:url').pathToFileURL(p).href},importModuleDynamically(){return unsupported('dynamic import adapter not certified')}});modules.set(p,m);return m;}
function linker(s,ref,extra){if(!s.startsWith('./')&&!s.startsWith('../'))return unsupported('nonrelative module specifier');if(extra&&extra.attributes&&Object.keys(extra.attributes).length)return unsupported('import attributes');return makeModule(path.resolve(path.dirname(ref.identifier),s));}
function recordError(e){report.outcome='error';report.diagnostic=String(e).slice(0,2000);try{const proto=Object.getPrototypeOf(e);if(known.has(proto)){const name=known.get(proto);if(isNativeError(e)||name==='Test262Error'){report.type=name;report.typed=true;}}}catch{}}
function installAssertions(){
 const original=vm.runInContext('assert',c);
 if(typeof original!=='function')return;
 const wrap=fn=>new Proxy(fn,{apply(target,self,args){
  report.assertionsEntered++;
  try{const v=Reflect.apply(target,self,args);report.assertionsReturned++;return v;}
  catch(e){report.assertionsThrew++;throw e;}
 }});
 for(const k of ['sameValue','notSameValue','throws','compareArray']){
  if(typeof original[k]==='function')original[k]=wrap(original[k]);
 }
 c.assert=wrap(original);
}
function installDone(){
 const original=vm.runInContext('$DONE',c);
 if(typeof original!=='function')return;
 const wrap=vm.compileFunction('return function $DONE(error){record(error);return original.apply(this,arguments)}',['record','original'],{parsingContext:c});
 c.$DONE=wrap(e=>{if(e)report.doneFailure++;else report.done++},original);
 doneCaptured=true;
}
(async()=>{
 try{
  const raw=fs.readFileSync(spec.file,'utf8');const source=spec.mode==='strict mode'?'"use strict";\n'+raw:raw;
  const compiled=spec.mode==='module'?makeModule(spec.file,source):new vm.Script(source,{filename:spec.file,importModuleDynamically(){return unsupported('dynamic import adapter not certified')}});
  if(['parse','early'].includes(spec.negative?.phase)){report.outcome='success';return;}
  report.phase='setup';
  for(const h of spec.includes){
   new vm.Script(fs.readFileSync(h,'utf8'),{filename:h}).runInContext(c);
   if(path.basename(h)==='assert.js')installAssertions();
   if(path.basename(h)==='doneprintHandle.js')installDone();
   if(path.basename(h)==='sta.js')capture('Test262Error',vm.runInContext('globalThis.Test262Error',c));
  }
  if(spec.mode==='module'){report.phase='resolution';await compiled.link(linker);}
  report.phase='runtime';
  if(spec.mode==='module')await compiled.evaluate();else compiled.runInContext(c);
  // Two real host checkpoints catch jobs and rejection notifications. No
  // invented timer API in the guest. Pending $DONE remains nonpassing.
  await new Promise(resolve=>setImmediate(resolve));await new Promise(resolve=>setImmediate(resolve));
  report.outcome='success';
 }catch(e){recordError(e);}
})().then(()=>{
 report.doneCaptured=doneCaptured;report.unhandled.push(...unhandled.values());
 fs.writeFileSync(spec.evidence,JSON.stringify(report),{flag:'wx'});
}).catch(e=>{report.adapterFailure=String(e);fs.writeFileSync(spec.evidence,JSON.stringify(report),{flag:'wx'});});
