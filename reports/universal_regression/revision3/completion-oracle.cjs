// Script Record completion, not console output or CommonJS return.
const vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
const [source,out]=process.argv.slice(2);
function primitive(v){
 if(v===undefined)return {kind:'undefined'};
 if(v===null)return {kind:'null'};
 if(typeof v==='number'){
  const b=Buffer.alloc(8);b.writeDoubleBE(Number.isNaN(v)?NaN:v);return {kind:'number',bits:b.toString('hex')};
 }
 if(typeof v==='boolean')return {kind:'boolean',value:v};
 if(typeof v==='string'){const units=[];for(let i=0;i<v.length;i++)units.push(v.charCodeAt(i));return {kind:'string',utf16:units};}
 return {kind:'unsupported_nonprimitive'};
}
const report={protocol:1,outcome:'incomplete',phase:'parse'};
try{
 const s=new vm.Script(fs.readFileSync(source,'utf8'),{filename:path.basename(source)});
 report.phase='runtime';
 const v=s.runInContext(vm.createContext({}));
 report.completion=primitive(v);report.outcome='success';
}catch(e){report.outcome='error';report.diagnostic=String(e);}
fs.writeFileSync(out,JSON.stringify(report),{flag:'wx'});
