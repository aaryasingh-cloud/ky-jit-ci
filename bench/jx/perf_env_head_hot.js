let topLevel=17;
function reader() { return topLevel; }
let total=0;
for(let i=0;i<120000;i++) total+=reader();
print(total);
