function eq(a,b){if(a!==b)throw Error("string protocol mismatch: "+JSON.stringify([a,b]));}
let p=String.prototype;
let to=p.toString,val=p.valueOf;
let s=new String("a");
eq(s.toString(),"a");eq(s.valueOf(),"a");
eq(to.call(p),"");eq(val.call("x"),"x");
eq(to.call(new String("\uD800")).charCodeAt(0),0xD800);
eq(s.toString,to);eq("a".toString,to);
for(const v of [undefined,null,42,{},true]){let threw=false;try{to.call(v)}catch(e){threw=e instanceof TypeError;}eq(threw,true);}
let threw=false;try{to()}catch(e){threw=e instanceof TypeError;}eq(threw,true);
p.toString=function(){return 42};
eq(String(s),"42");eq(new String(s).valueOf(),"42");eq(s.toString(),42);eq("a".toString(),42);
eq(s.charAt(0),"4");eq(String(p),"42");
p.toString=to;p.valueOf=function(){return 7};
eq(""+s,"7");eq(s.valueOf(),7);
p.valueOf=val;
let count=0;
Object.defineProperty(p,"valueOf",{get(){count++;return val;},configurable:true});
eq(""+s,"a");eq(count,1);
Object.defineProperty(p,"valueOf",{value:val,writable:true,configurable:true});
delete p.toString;
eq(s.toString(),"[object String]");
eq(String(s),"[object String]");
Object.defineProperty(p,"toString",{value:to,writable:true,configurable:true});
let alternate={toString(){return "custom";}};
Object.setPrototypeOf(s,alternate);eq(String(s),"custom");
print("string-wrapper-protocol-ok");
