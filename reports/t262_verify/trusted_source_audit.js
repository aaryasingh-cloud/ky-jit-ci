'use strict';
const fs=require('fs'),path=require('path'),crypto=require('crypto');
const base='/tmp/jx-test262-official/node_modules/test262-stream/lib';
const builder=require(base+'/builder'),scenarios=require(base+'/create-scenarios');
const root=process.argv[2],out=process.argv[3];
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
function* walk(dir){for(const n of fs.readdirSync(dir,{withFileTypes:true}).sort((a,b)=>a.name.localeCompare(b.name))){const p=path.join(dir,n.name);if(n.isDirectory())yield* walk(p);else if(n.isFile()&&n.name.endsWith('.js')&&!n.name.startsWith('.')&&!p.includes('_FIXTURE'))yield p;}}
const fd=fs.openSync(out,'wx');let files=0,rows=0,bad=0,errors=0;
for(const p of walk(path.join(root,'test'))){
 const rel=path.relative(root,p),original=fs.readFileSync(p);files++;
 try {
 const record=builder(rel,original.toString('utf8'),{test262Dir:root,includesDir:path.join(root,'harness')});
 for(const t of scenarios(record)){
 const compiled=Buffer.from(t.contents,'utf8'),offset=compiled.length-original.length;
 const preserved=offset>=0&&compiled.subarray(offset).equals(original);
 if(!preserved)bad++;
 fs.writeSync(fd,JSON.stringify({file:rel,scenario:t.scenario,source_sha256:hash(original),compiled_sha256:hash(compiled),original_offset:offset,preserved})+'\n');rows++;
 }
 }catch(e){errors++;fs.writeSync(fd,JSON.stringify({file:rel,error:String(e)})+'\n');}
}
fs.closeSync(fd);console.log(JSON.stringify({files,scenarios:rows,source_mismatches:bad,errors}));
if(bad||errors)process.exitCode=1;
