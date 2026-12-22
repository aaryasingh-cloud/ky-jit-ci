function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var a=[1,,3],log=[],p;
p=new Proxy(Array.prototype,{
 get(t,k,r){eq(r,a);log.push("g:"+k);return k==="1"?9:Reflect.get(t,k,r);},
 set(t,k,v,r){eq(r,a);log.push("s:"+k);return Reflect.defineProperty(r,k,{value:v,writable:true,enumerable:true,configurable:true});}
});
Object.setPrototypeOf(a,p);
eq(a[0],1);eq(a[1],9);eq(a[3],undefined);
a[0]=5;eq(a[0],5);a[1]=6;eq(a[1],6);a[4]=7;eq(a[4],7);eq(a.length,5);
eq(log.join(","),"g:1,g:3,s:1,s:4");
print("PASS");
