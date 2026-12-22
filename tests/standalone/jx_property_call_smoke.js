var out = typeof print === "function" ? print : function (s) { console.log(s); };
function check(x, why) { if (!x) { throw new Error(why); } }
var x = { a: 1, b: 2, c: 3 };
var sum = 0;
for (var i = 0; i < 2500; ++i) {
  sum += x.a;
  sum += x["b"];
  sum += x.c;
}
check(sum === 15000, "own-data sum");
var observed = 0;
var parent = {};
Object.defineProperty(parent, "v", {
  configurable: true,
  get: function () { observed++; return observed; }
});
var child = Object.create(parent);
var getTotal = 0;
for (var j = 0; j < 17; j++) getTotal += child.v;
check(getTotal === 153 && observed === 17, "getter must fire once per read");
var called = 0;
var proxy = new Proxy({ a: 4 }, {
  get: function (target, key, recv) {
    called++;
    return Reflect.get(target, key, recv);
  }
});
var n = proxy.a + proxy.a;
check(n === 8 && called === 2, "proxy trap count");
function add(a,b) { return this.base + a + b; }
var b = add.bind({base:10}, 5);
check(b(6) === 21, "bound function this+args");
function make(x) {
  return function (y) { return x + y; };
}
var inc = make(17);
var total = 0;
for (var k = 0; k < 1000; k++) total += inc(3);
check(total === 20000, "closure return values");
var thrown = false;
var throwing = Object.create(null);
Object.defineProperty(throwing, "value", {
  get: function () { throw new TypeError("getter exploded"); }
});
try { throwing.value; } catch (e) { thrown = e instanceof TypeError; }
check(thrown, "throwing getter must throw TypeError");
out("OWN_PROXY_GETTER_BOUND_CLOSURE_OK");
