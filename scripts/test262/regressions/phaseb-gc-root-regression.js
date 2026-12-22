var foreign=$262.createRealm().global;
var visits=0;
var C=new Proxy(new foreign.Function(),{get:function(target,key,receiver){
 if(key!=='prototype')return Reflect.get(target,key,receiver);
 visits++;
 // The fallback prototype must survive all allocations performed by a
 // user-defined getter before the Reflect continuation resumes.
 var transient=[];
 for (var i=0;i<30000;i++) transient.push({n:i,v:'x'+i});
 return null;
}});
var t=Reflect.construct(Int8Array,[3],C);
if(visits!==1 || Object.getPrototypeOf(t)!==foreign.Int8Array.prototype)throw Error('TypedArray fallback lost after guest allocations');
var buffer=Reflect.construct(ArrayBuffer,[16],C);
if(visits!==2 || Object.getPrototypeOf(buffer)!==foreign.ArrayBuffer.prototype)throw Error('ArrayBuffer fallback lost after guest allocations');
var view=Reflect.construct(DataView,[buffer],C);
if(visits!==3 || Object.getPrototypeOf(view)!==foreign.DataView.prototype)throw Error('DataView fallback lost after guest allocations');
print('PHASEB_GC_ROOT_OK');
