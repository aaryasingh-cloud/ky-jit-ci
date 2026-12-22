var o={x:0,y:1},sum=0;
for(var i=0;i<200000;i++){o.x=o.x+o.y;sum+=o.y;}
print(o.x+sum);
