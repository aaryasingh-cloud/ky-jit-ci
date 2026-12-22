const out=typeof console==="object"?s=>console.log(s):print;
function check(c,m){if(!c)throw Error(m);}
for(const C of [Map,WeakMap,WeakSet]){
 const p=C.prototype,key={},map=C!==WeakSet,m=map?"set":"add",g=map?"get":"has";
 let calls=0;
 const old=Object.getOwnPropertyDescriptor(p,m);
 const instance=new C();
 check(instance[m]===old.value,"shared method identity");
 check(!Object.hasOwn(instance,m),"not own");
 check(old.writable&&!old.enumerable&&old.configurable,"descriptor");
 Object.defineProperty(p,m,{get(){calls++;return old.value;},configurable:true});
 const n=new C(map?[[key,42]]:[key]);
 check(calls===1,"Get adder once");
 check(n[g](key)===(map?42:true),"contents");
 Object.defineProperty(p,m,old);
 let err=false;try{old.value.call({},key,1);}catch(e){err=e instanceof TypeError;}
 check(err,"brand");
 delete p[m];check(instance[m]===undefined,"deleted method");
 Object.defineProperty(p,m,old);
}
check(Map.prototype.entries===Map.prototype[Symbol.iterator],"iterator identity");
check(Map.prototype.set!==WeakMap.prototype.set,"different brand");
out("COLLECTION_PROTOTYPES_OK");
