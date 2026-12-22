let obj={value:0, count:9};
let total=0;
for(let i=0;i<500000;i++){
  obj.value=i;
  total+=obj.value;
}
print(total+obj.count);
