// Standalone regression oracle; each successful assertion prints a marker.
// Same source is runnable with JX --tier=vm-only and Node (print shim only in Node).
function check(name, condition) {
  if (!condition) throw new Error('ROUND55_FAIL:' + name);
  print('ROUND55_PASS:' + name);
}
var method = String.prototype.at;
check('callable', typeof method === 'function');
check('name', method.name === 'at');
check('length', method.length === 1);
var descriptor = Object.getOwnPropertyDescriptor(String.prototype, 'at');
check('writable', descriptor.writable === true);
check('nonenumerable', descriptor.enumerable === false);
check('configurable', descriptor.configurable === true);
check('relative-negative', method.call('abcd', -1) === 'd');
check('relative-second', method.call('abcd', -2) === 'c');
check('negative-zero', method.call('abcd', -0) === 'a');
check('nan', method.call('abcd', NaN) === 'a');
check('pos-infinity', method.call('abcd', Infinity) === undefined);
check('neg-infinity', method.call('abcd', -Infinity) === undefined);
check('out-of-bounds', method.call('abcd', 9) === undefined);
check('surrogate-unit', method.call('\uD834\uDF06', 1).charCodeAt(0) === 0xDF06);
print('ROUND55_PROBE_DONE');
