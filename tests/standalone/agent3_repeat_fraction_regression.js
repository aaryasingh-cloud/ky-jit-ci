function check(condition,label){if(!condition)throw new Error(label);}
for(var x of [-0.999,-0.75,-0.5,-0.25,-0.01,-0,0,0.5,0.999]) {
  check("A😀".repeat(x)==="","fractional toward zero: "+x);
  check("".repeat(x)==="","empty fractional toward zero: "+x);
}
for(var x of [-1,-1.01,-2,-Infinity,Infinity]){
  var threw=false;
  try{"A".repeat(x)}catch(e){threw=e instanceof RangeError;}
  check(threw,"negative integer/infinity must throw: "+x);
}
check("A😀".repeat(1.99)==="A😀","positive fractional truncation");
check("é".repeat(2.2)==="éé","positive fractional repeat");
check("😀".repeat(2).length===4,"UTF-16 pair preserved");
print("AGENT3_REPEAT_FRACTION_REGRESSION_OK");
