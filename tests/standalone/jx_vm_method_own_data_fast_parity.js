// Strict-VM method-call [[Get]]: own data, dynamic mutation, getter, proxy, prototype.
function check(ok, label) { if (!ok) throw new Error('method parity: ' + label); }
var obj = { n: 1, f: function(x) { return this.n + x; } };
var sum = 0;
for (var i = 0; i < 20000; i++) { sum += obj.f(2); }
check(sum === 60000, 'stable own-data method');
obj.f = function(x) { return this.n + x + 1; };
check(obj.f(3) === 5, 'live field mutation');
var calls = 0;
var getterObj = { n: 8 };
Object.defineProperty(getterObj, 'f', {
  configurable: true,
  get: function() { calls++; return function(x) { return this.n + x; }; }
});
check(getterObj.f(2) === 10 && calls === 1, 'getter side effects');
var proto = { f: function(x) { return this.n * x; } };
var child = Object.create(proto);
child.n = 6;
check(child.f(7) === 42, 'prototype method');
var receiver = { n: 4, f: function(x) { return this.n + x; } };
var proxyHits = 0;
var proxy = new Proxy(receiver, {
  get: function(target, key, thisArg) {
    proxyHits++;
    return Reflect.get(target, key, thisArg);
  }
});
check(proxy.f(9) === 13 && proxyHits >= 1, 'proxy method');
var strict = { f: function() { 'use strict'; return this; } };
check(strict.f() === strict, 'strict receiver');
var noMethod = { x: 1 };
var threw = false;
try { noMethod.f(); } catch(e) { threw = e instanceof TypeError; }
check(threw, 'missing callable throws');
print('JX_METHOD_OWN_DATA_PASS');
