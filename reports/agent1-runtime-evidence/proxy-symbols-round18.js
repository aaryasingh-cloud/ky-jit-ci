function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var s=Symbol("a"),t=Symbol("b"),o={x:1};o[s]=2;Object.defineProperty(o,t,{value:3});
var a=Object.getOwnPropertySymbols(o);eq(a.length,2);eq(a[0],s);eq(a[1],t);
var log=[],p=new Proxy(o,{ownKeys(){log.push("keys");return [t,"x",s];},getOwnPropertyDescriptor(){throw 0;}});
a=Object.getOwnPropertySymbols(p);eq(a.length,2);eq(a[0],t);eq(a[1],s);eq(log.join(","),"keys");
eq(Object.getOwnPropertySymbols("str").length,0);
var threw=false;try{Object.getOwnPropertySymbols(null);}catch(e){threw=e instanceof TypeError;}eq(threw,true);
print("PASS");
