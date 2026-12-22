var T = Object.getPrototypeOf(Int8Array);
function ck(C, name, n) {
  var a=Object.getOwnPropertyDescriptor(C,'name');
  var b=Object.getOwnPropertyDescriptor(C,'length');
  var c=Object.getOwnPropertyDescriptor(C,'prototype');
  if (C.name!==name || C.length!==n || !a || !b || !c) throw Error(name+' metadata missing');
  if (a.value!==name||a.writable||a.enumerable||!a.configurable) throw Error(name+' name');
  if (b.value!==n||b.writable||b.enumerable||!b.configurable) throw Error(name+' length');
  if(c.writable||c.enumerable||c.configurable)throw Error(name+' prototype');
}
ck(T,'TypedArray',0);ck(DataView,'DataView',1);
for(var op of ['from','of']){var d=Object.getOwnPropertyDescriptor(T,op);if(!d||d.writable!==true||d.enumerable!==false||d.configurable!==true||typeof d.value!=='function')throw Error('TypedArray '+op);}
var s=Object.getOwnPropertyDescriptor(T,Symbol.species);
if(!s||typeof s.get!=='function'||s.set!==undefined||s.enumerable||!s.configurable)throw Error('species descriptor');
print('NATIVE_CTORS_OK');
