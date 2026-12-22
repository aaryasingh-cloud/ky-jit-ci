function check(n,ok) {if (!ok) throw new Error('ROUND55_DESCRIPTOR_FAIL:'+n);print('ROUND55_DESCRIPTOR_PASS:'+n);}
var methods=['add','and','compareExchange','exchange','isLockFree','load','notify','or','pause','store','sub','wait','waitAsync','xor'];
var arities=[3,3,4,3,1,2,3,3,0,3,3,4,4,3];
check('global-descriptor',Object.getOwnPropertyDescriptor(globalThis,'Atomics').enumerable===false);
for(var i=0;i<methods.length;i++) {
  var m=Atomics[methods[i]];
  // Node 22 predates Atomics.pause; JX Test262 checks it independently.
  if (m===undefined) {print('ROUND55_NODE_UNAVAILABLE:'+methods[i]);continue;}
  var d=Object.getOwnPropertyDescriptor(m,'length');
  check('function-descriptor-'+methods[i],!!d && d.value===arities[i] && d.writable===false && d.enumerable===false && d.configurable===true);
  check('own-length-'+methods[i],Object.prototype.hasOwnProperty.call(m,'length'));
  check('function-names-'+methods[i],Object.getOwnPropertyNames(m).indexOf('length')>=0);
}
var original=Atomics.add;
check('delete-length',delete original.length===true && !Object.prototype.hasOwnProperty.call(original,'length'));
check('inherited-length',original.length===0);
print('ROUND55_DESCRIPTOR_DONE');
