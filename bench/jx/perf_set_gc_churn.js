let sum=0;
let keeper={x:0, y:17};
for(let i=0;i<100000;i++){
 let temporary={x:i};
 temporary.x=i+1;
 sum+=temporary.x;
 keeper.x=i;
 if((i%100)===0){let nested={a:keeper};nested.a.x=i+2;}
}
print(sum+keeper.x+keeper.y);
