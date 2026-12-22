function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var target={get x(){return this.tag;},0:8},calls=[],child,marker={};
var handler={get(t,k,r){eq(this,handler);eq(t,target);eq(r,child);calls.push(k);if(k==="boom")throw marker;return Reflect.get(t,k,r);}};
child=Object.create(new Proxy(new Proxy(target,handler),{}));
Object.defineProperty(child,"tag",{value:42,writable:true});
eq(child.x,42);eq(child[0],8);eq(Reflect.get(child,"x"),42);
Object.defineProperty(child,"x",{value:7});eq(child.x,7);
eq(calls.join(","),"x,0,x");
var caught=false;try{child.boom;}catch(e){eq(e,marker);caught=true;}eq(caught,true);
print("PASS");
