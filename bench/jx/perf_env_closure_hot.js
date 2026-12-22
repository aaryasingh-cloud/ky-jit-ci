let total=0;
function factory(start) {
 let captured=start;
 return function inner() {return captured;};
}
for(let i=0;i<1200;i++){
 const inner=factory(i);
 for(let j=0;j<140;j++)total+=inner();
}
print(total);
