function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var o={};
Object.defineProperty(o,new String("Hello"),{value:1});
Object.defineProperty(o,new Boolean(true),{value:2});
Object.defineProperty(o,new Number(123),{value:3});
eq(o.Hello,1);eq(o.true,2);eq(o[123],3);
var b=new Boolean(false);b.toString=function(){return "override";};
Object.defineProperty(o,b,{value:4});eq(o.override,4);
print("PASS");
