// Contract + differential set for the object property ADD path
// (`this.field = v` on a fresh plain object — the constructor pattern).
//
// Every line below is an observable consequence of ONE add. A native
// fast lane for the add must produce byte-identical results to the generic
// `[[Set]]` walk: same own-property order, same descriptor flags, same
// `in`/`hasOwnProperty` answers, the same setter/getter/Proxy behaviour, and
// the same failures for frozen / sealed / non-extensible receivers.
//
// `OUT` is the accumulated log; `print(OUT)` makes the file runnable directly
// (node and `jx`), and `tests/vm_clean_add.rs` embeds the same source and
// compares the log of the two lanes against the value recorded here.

var OUT = [];
function L(v) { OUT.push(String(v)); }

// 1. Constructor adds: order, values, descriptor flags, in/hasOwnProperty.
function Pt(x, y) { this.x = x; this.y = y; }
var p = new Pt(1, 2);
var d = Object.getOwnPropertyDescriptor(p, "x");
L(Object.keys(p).join(","));
L(p.x + "|" + p.y);
L("x" in p);
L(p.hasOwnProperty("y"));
L(d.writable + "|" + d.enumerable + "|" + d.configurable);

// 2. The same add sequence on a literal object lands on the same shape.
var lit = { x: 1, y: 2 };
L(Object.keys(lit).join(","));
L(lit.x === p.x && lit.y === p.y);

// 3. Overwrite after add, then delete and re-add (shape goes back and forth).
var o3 = {};
o3.a = 1;
o3.a = 5;
var del = delete o3.a;
o3.a = 7;
L(o3.a + "|" + del + "|" + Object.keys(o3).join(","));

// 4. Own setter: the write runs the setter and adds a DIFFERENT field.
var o4 = { set v(x) { this._v = x * 2; } };
o4.v = 3;
L("v" in o4);
L(o4._v);

// 5. Own getter-only: the write is a silent no-op in sloppy code.
var o5 = { get g() { return 1; } };
o5.g = 5;
L(o5.g);

// 6. Setter on the prototype.
var proto6 = { set s(x) { this._s = x; } };
var o6 = Object.create(proto6);
o6.s = 7;
L(o6.hasOwnProperty("s") + "|" + o6._s);

// 7. Getter-only on the prototype: no own property is created.
var proto7 = { get q() { return 2; } };
var o7 = Object.create(proto7);
o7.q = 9;
L(o7.hasOwnProperty("q") + "|" + o7.q);

// 8. Writable inherited data is shadowed by a plain add.
var proto8 = { w: 1 };
var o8 = Object.create(proto8);
o8.w = 2;
L(o8.w + "|" + proto8.w + "|" + o8.hasOwnProperty("w"));

// 9. Non-writable inherited data blocks the add.
var proto9 = {};
Object.defineProperty(proto9, "nw", { value: 1, writable: false });
var o9 = Object.create(proto9);
o9.nw = 5;
L(o9.hasOwnProperty("nw") + "|" + o9.nw);

// 10. Frozen / sealed / non-extensible receivers (sloppy: silent no-op).
var fz = Object.freeze({});
fz.x = 1;
var sl = Object.seal({});
sl.y = 2;
var ne = Object.preventExtensions({});
ne.z = 3;
L(typeof fz.x + "|" + typeof sl.y + "|" + typeof ne.z);
L(Object.keys(fz).length + "|" + Object.keys(sl).length + "|" + Object.keys(ne).length);

// 11. Strict mode turns the same failures into TypeErrors.
function strictKinds() {
  "use strict";
  var r = [];
  var f = Object.freeze({});
  try { f.x = 1; r.push("no-throw"); } catch (e) { r.push(e.constructor.name); }
  var proto = { get g() { return 1; } };
  var o = Object.create(proto);
  try { o.g = 1; r.push("no-throw"); } catch (e) { r.push(e.constructor.name); }
  var p2 = {};
  Object.defineProperty(p2, "nw", { value: 1, writable: false });
  var o2 = Object.create(p2);
  try { o2.nw = 1; r.push("no-throw"); } catch (e) { r.push(e.constructor.name); }
  return r.join(",");
}
L(strictKinds());

// 12. Proxy receiver: the set trap runs, the target gains the field.
var traps = [];
var px = new Proxy({}, {
  set(t, k, v) { traps.push(k + "=" + v + "," + typeof t[k]); t[k] = v; return true; }
});
px.pz = 9;
L(traps.join("|"));
L(px.pz);

// 13. Private fields and public class fields on the same instance.
class C13 {
  #p = 0;
  x = 1;
  setP(v) { this.#p = v; }
  getP() { return this.#p; }
}
var c13 = new C13();
c13.setP(5);
c13.y = 6;
L(c13.x + "|" + c13.getP() + "|" + c13.y);

// 14. Class field add across an inheritance chain, plus a prototype setter.
class B14 { set v(x) { this._v = x; } }
class D14 extends B14 { w = 3; }
var d14 = new D14();
d14.v = 4;
L(d14.w + "|" + d14._v);

// 15. Index and symbol keys are not named adds.
var o15 = {};
o15[0] = "a";
o15[1] = "b";
var sym = Symbol("s");
o15[sym] = 3;
L(o15[0] + "|" + o15[1] + "|" + Object.keys(o15).join(",") + "|" + o15[sym]);

// 16. Constructor add followed by an own-slot read (the add's own IC read).
function P16(x) { this.x = x; }
P16.prototype.get = function () { return this.x; };
var a16 = new P16(4);
L(a16.get() + "|" + a16.x);

// 17. Many adds in one object keep insertion order and `in`.
var o17 = {};
var names = ["b", "a", "c", "e", "d"];
for (var i17 = 0; i17 < names.length; i17++) o17[names[i17]] = i17;
L(Object.keys(o17).join(","));
L("e" in o17);
L(o17.$nope === undefined);

// 18. Null-prototype receiver (no chain at all).
var o18 = Object.create(null);
o18.k = 1;
L(o18.k + "|" + Object.keys(o18).join(","));

// 19. `with`-free environment record add: a plain global write.
var g19 = 0;
g19 = 41 + 1;
L(g19);

// 20. A prototype mutated AFTER the adds must be observed by the next add.
function Pt20(x) { this.x = x; }
var h20 = new Pt20(1);
var proto20 = Object.getPrototypeOf(h20);
Object.defineProperty(proto20, "y", { set(v) { this._y = v; }, configurable: true });
h20.y = 5;
L(h20.hasOwnProperty("y") + "|" + h20._y);
delete proto20.y;
h20.y = 6;
L(h20.hasOwnProperty("y") + "|" + h20.y);

// 21. Churn: 2000 constructor adds, then a read of every value.
function Pair(a, b) { this.left = a; this.right = b; }
var sum = 0;
for (var i21 = 0; i21 < 2000; i21++) {
  var pr = new Pair(i21, i21 * 2);
  sum += pr.left + pr.right;
}
L(sum);

if (typeof print === "function") print(OUT.join("\n"));
else if (typeof console !== "undefined" && console.log) console.log(OUT.join("\n"));
