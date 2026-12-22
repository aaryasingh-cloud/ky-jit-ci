let obj={value:0};
Object.defineProperty(obj,"value",{value:0,writable:true,enumerable:true,configurable:true});
let total=0;
for(let i=0;i<250000;i++){
  obj.value=i;
  total+=obj.value;
}
print(total);
