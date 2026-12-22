// Proposal nonextensible-applies-to-private: one observable check for a group
// of private methods/accessors, and one check per subsequently added field.
function check(condition, label) { if (!condition) throw Error(label); }
class Base { constructor(obj) { return obj; } }
class Derived extends Base {
  #m() {} #n() {} get #a() { return 1; } #f = 2; #g = 3;
  static state(o) { return [#m in o, #n in o, #a in o, #f in o, #g in o].map(Number).join(""); }
}
var log = [], o;
o = new Proxy({}, { isExtensible() { log.push(Derived.state(o)); return true; } });
new Derived(o); log.push(Derived.state(o));
check(log.join(",") === "00000,11100,11110,11111", "private group check ordering");
var calls = 0, denied = new Proxy(Object.preventExtensions({}), {isExtensible(){ calls++; return false; }});
var threw = false; try { new Derived(denied); } catch (e) { threw = e instanceof TypeError; }
check(threw && calls === 1 && Derived.state(denied) === "00000", "reject before private installation");
class NoPrivate extends Base { x=1; }
var ordinary = 0; new NoPrivate(new Proxy({}, {isExtensible(){ ordinary++; return true; }}));
check(ordinary === 0, "no unnecessary trap");
print("PRIVATE_METHOD_GROUP_OK");
