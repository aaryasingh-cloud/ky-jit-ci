// Exact Script/Module grammar parsing, no linking or execution.
const fs=require('node:fs'),vm=require('node:vm');
for(const c of JSON.parse(fs.readFileSync(process.argv[2],'utf8'))){
 const row={id:c.id,status:'inconclusive'};
 try{
  const source=fs.readFileSync(c.path,'utf8');
  try{
   if(c.goal==='module')new vm.SourceTextModule(source,{identifier:c.path});
   else new vm.Script(source,{filename:c.path});
   row.status='accepted';
  }catch(e){row.diagnostic=String(e).slice(0,400);if(e instanceof SyntaxError)row.status='rejected';}
 }catch(e){row.diagnostic=String(e).slice(0,400);}
 console.log(JSON.stringify(row));
}
