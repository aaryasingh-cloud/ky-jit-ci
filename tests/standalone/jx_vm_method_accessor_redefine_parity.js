function check(v, label) { if (!v) throw new Error('method overwrite '+label); }
var obj = { count: 8, f: function(n){ return this.count + n; } };
check(obj.f(2) === 10, 'data before redefinition');
var gets = 0;
Object.defineProperty(obj, 'f', {
  configurable: true,
  get: function() {
    gets++;
    return function(n) { return this.count * n; };
  }
});
check(obj.f(3) === 24, 'accessor override');
check(gets === 1, 'getter once');
Object.defineProperty(obj, 'f', {
  configurable: true,
  writable: true,
  value: function(n) { return n - this.count; }
});
check(obj.f(100) === 92, 'data after accessor');
var setterHits = 0;
Object.defineProperty(obj, 'f', {
  configurable: true,
  set: function(v) { setterHits++; this.count = v; }
});
obj.f = 19;
check(setterHits === 1 && obj.count === 19, 'setter transition');
var threw = false;
try { obj.f(7); } catch (e) { threw = e instanceof TypeError; }
check(threw, 'setter-only is not callable');
print('JX_METHOD_ACCESSOR_REDEFINE_PASS');
