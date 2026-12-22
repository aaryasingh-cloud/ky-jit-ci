let total=0;
for(let i=0;i<10000;i++){
 let o={value:i,tag:9};
 if((i&1)===0)Object.defineProperty(o,"value",
   {value:i,writable:false,configurable:true});
 o.value=i+1;
 total+=o.value;
 Object.defineProperty(o,"value",
   {value:i,writable:true,configurable:true});
 o.value=i+2;
 total+=o.value;
}
print(total);
