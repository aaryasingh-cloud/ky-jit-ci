let object = {longField:"abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz0123456789"};
let n=0;
for (let i=0;i<200000;i++) n+=object.longField.length;
print(n);
