// Independent Node/V8 oracle ONLY, not JX cross-realm conformance evidence.
const vm=require('node:vm');
const foreign=vm.runInContext('this',vm.createContext({}));
const names=['source','global','ignoreCase','multiline','dotAll','hasIndices','sticky','unicode','unicodeSets'];
let checked=0;
for(const name of names){
  const primary=Object.getOwnPropertyDescriptor(RegExp.prototype,name)?.get;
  const other=Object.getOwnPropertyDescriptor(foreign.RegExp.prototype,name)?.get;
  if(typeof primary!=='function'||typeof other!=='function')throw Error('missing getter '+name);
  if(RegExp.prototype===foreign.RegExp.prototype)throw Error('realm prototype alias');
  if(TypeError===foreign.TypeError)throw Error('realm constructor alias');
  let a=false,b=false;
  try{primary.call(foreign.RegExp.prototype)}catch(e){a=e instanceof TypeError;}
  try{other.call(RegExp.prototype)}catch(e){b=e instanceof foreign.TypeError;}
  if(!a||!b)throw Error(name+' cross realm getter failed '+a+','+b);
  checked+=2;
}
process.stdout.write(JSON.stringify({engine:'Node/V8 oracle only',checked,realmsDistinct:true,regexpPrototypesDistinct:true,typeErrorConstructorsDistinct:true})+'\n');
