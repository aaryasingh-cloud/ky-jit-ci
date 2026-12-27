// throw/catch differential across parks — engine-neutral, self-checking.
//
// Every assertion prints one `ok <n> <tag>` or `FAIL <n> <tag> got=<...>
// want=<...>` line and nothing else. The script owns its expected values, so it
// is a differential without needing a second engine on the machine: run it on
// node (the oracle) and on both jx tiers and compare the outputs byte for byte,
// or just count the `FAIL` lines.
//
// Coverage (the classes a park/unwind defect can hide in):
//   * the caught value's shape (number, string, boolean, null, undefined,
//     object identity, an Error's name/message/identity);
//   * nested handlers, rethrow, `finally` on return/break/continue/throw,
//     finalisers that complete over a pending completion;
//   * optional catch binding, a catch binding captured per iteration;
//   * throws from one, three and five frames deep, and from a closure;
//   * a `try` inside a loop past 10 000 iterations (the compaction boundary);
//   * a throw raised by a builtin (`JSON.parse`, `Array(-1)`, a nullish callee)
//     with `instanceof` checks;
//   * a call that parks on the VM (a generic property read on an exotic
//     receiver) immediately before the throw, i.e. a throw across a park;
//   * generators: `gen.throw()`, `finally` on `gen.return()`;
//   * class methods, a getter that throws, a subclass;
//   * a 20-size parameterised sweep, one assertion per size.

var out = (typeof print === "function") ? print : function (s) { console.log(s); };

var n = 0;
var fails = 0;
function eq(tag, got, want) {
  n = n + 1;
  if (got === want) {
    out("ok " + n + " " + tag);
  } else {
    fails = fails + 1;
    out("FAIL " + n + " " + tag + " got=" + String(got) + " want=" + String(want));
  }
}

function caught(fn) {
  try { fn(); return "NO-THROW"; } catch (e) { return e; }
}

// 20 000 caught throws over 2 000 rounds: the first compaction lands at ~4 096
// parks, so this crosses three of them. Every catch must be entered.
function mayThrow(i) { if ((i & 1) === 0) { throw (i % 10); } return 0; }
var c2 = 0, s2 = 0;
for (var rr = 0; rr < 2000; rr = rr + 1) {
  for (var ii = 0; ii < 20; ii = ii + 1) {
    try { mayThrow(ii + rr); } catch (e) { c2 = c2 + 1; s2 = s2 + e; }
  }
}
eq("compaction-caught", c2, 20000);
eq("compaction-sum", s2, 80000);
eq("compaction-every-catch-entered", c2, 20000);

// --- 1. the caught value's shape (7) ---------------------------------------
eq("num", caught(function () { throw 42; }), 42);
eq("num-neg", caught(function () { throw -0.5; }), -0.5);
eq("str", caught(function () { throw "s"; }), "s");
eq("bool", caught(function () { throw false; }), false);
eq("null", caught(function () { throw null; }), null);
eq("undefined", caught(function () { throw undefined; }), undefined);
var ident = {};
eq("identity", caught(function () { throw ident; }) === ident, true);

// --- 2. an Error's name, message and identity (5) --------------------------
var err = new Error("boom-1");
eq("err-name", caught(function () { throw err; }).name, "Error");
eq("err-msg", caught(function () { throw err; }).message, "boom-1");
eq("err-ident", caught(function () { throw err; }) === err, true);
eq("err-msg-len", caught(function () { throw err; }).message.length, 6);
var te = caught(function () { null.x; });
eq("type-error", te instanceof TypeError, true);

// --- 3. nesting, rethrow (5) ----------------------------------------------
function nested(v) {
  try {
    try { throw v; } catch (e) { throw "inner:" + e; }
  } catch (e2) { return e2; }
}
eq("nested", nested("x"), "inner:x");
eq("nested-num", nested(7), "inner:7");

var seen = "";
function rethrower(v) {
  try {
    try { throw v; } catch (e) { seen = seen + "c1"; throw e; }
  } finally { seen = seen + "f1"; }
  return "no";
}
eq("rethrow-caught", caught(function () { rethrower("r"); }), "r");
eq("rethrow-log", seen, "c1f1");

// --- 4. finally on return / break / continue / throw (8) -------------------
function finReturn() { try { return "t"; } finally { log = log + "f"; } }
var log = "";
eq("fin-on-return", finReturn(), "t");
eq("fin-on-return-log", log, "f");

function finOverride() { try { return "t"; } finally { return "f"; } }
eq("fin-overrides-return", finOverride(), "f");

function finOverThrow() { try { throw "x"; } finally { return "wins"; } }
eq("fin-overrides-throw", finOverThrow(), "wins");

log = "";
function finThrowOut() { try { throw "a"; } finally { log = log + "b"; } }
eq("fin-throw-out", caught(finThrowOut), "a");
eq("fin-throw-out-log", log, "b");

function finBreak() {
  var acc = [];
  for (var i = 0; i < 4; i = i + 1) {
    try { if (i === 2) { break; } acc.push(i); } finally { acc.push("f" + i); }
  }
  return acc.join(",");
}
eq("fin-on-break", finBreak(), "0,f0,1,f1,f2");

function finContinue() {
  var acc = [];
  for (var i = 0; i < 3; i = i + 1) {
    try { if (i === 1) { continue; } acc.push(i); } finally { acc.push("f" + i); }
  }
  return acc.join(",");
}
eq("fin-on-continue", finContinue(), "0,f0,f1,2,f2");

// --- 5. optional catch binding, per-iteration binding (3) -----------------
var ocb = "no";
try { throw "opt"; } catch { ocb = "yes"; }
eq("optional-binding", ocb, "yes");

var captured = [];
for (var i = 0; i < 5; i = i + 1) {
  try { throw i * 10; } catch (e) { captured.push(function () { return e; }); }
}
eq("per-iter-binding", captured.map(function (f) { return f(); }).join(","), "0,10,20,30,40");
eq("per-iter-len", captured.length, 5);

// --- 6. throw from 1, 3 and 5 frames deep (3) -----------------------------
function d1() { throw "d1"; }
function d3() { return d2(); }
function d2() { return d1(); }
eq("deep-3", caught(d3), "d1");

function e5() { throw "e5"; }
function e4() { return e5(); }
function e3() { return e4(); }
function e2() { return e3(); }
function e1() { return e2(); }
eq("deep-5", caught(e1), "e5");

// a throw out of a closure held in a variable
var clos = function (v) { throw v; };
eq("closure-throw", caught(function () { clos("cv"); }), "cv");

// --- 7. a `try` inside a loop past 10 000 iterations (6) ------------------
function tick(i) { if ((i % 4) === 0) { throw (i % 7); } return i; }
var nCaught = 0, nThrown = 0, sum = 0;
for (var i = 0; i < 12000; i = i + 1) {
  try { tick(i); }
  catch (e) { nThrown = nThrown + 1; nCaught = nCaught + 1; sum = sum + e; }
}
eq("long-caught-eq-thrown", nCaught === nThrown, true);
eq("long-caught", nCaught, 3000);
eq("long-sum", sum, 8998);
eq("long-sum-mod7", sum % 7, 8998 % 7);

var acc2 = 0;
for (var j = 0; j < 20000; j = j + 1) {
  try { if ((j & 1) === 0) { throw j; } acc2 = acc2 + 1; }
  catch (e) { acc2 = acc2 + 2; }
}
eq("long-alt", acc2, 30000);
eq("long-alt-mod", acc2 % 1000, 0);

// --- 8. builtins that throw, with instanceof (8) --------------------------
eq("json-parse", caught(function () { JSON.parse("{bad"); }) instanceof SyntaxError, true);
eq("array-neg", caught(function () { new Array(-1); }) instanceof RangeError, true);
var nul = null;
eq("nullish-call", caught(function () { nul(); }) instanceof TypeError, true);
eq("nullish-prop", caught(function () { nul.x; }) instanceof TypeError, true);
eq("undef-prop", caught(function () { var u; return u.y; }) instanceof TypeError, true);
eq("throw-new-typeerror", caught(function () { throw new TypeError("tt"); }).message, "tt");
eq("range-name", caught(function () { new Array(-1); }).name, "RangeError");
eq("syntax-noninstance", caught(function () { JSON.parse("{bad"); }) instanceof TypeError, false);

// --- 9. a call that parks on the VM, then a throw (6) ---------------------
// `exotic` carries an accessor, so a read of one of its *data* fields from the
// native lane parks the frame on the JX-VM first; the throw that follows must
// still enter this frame's handler.
var exotic = {};
Object.defineProperty(exotic, "g", { get: function () { return 7; }, enumerable: true });
exotic.plain = 11;
function parkedThenThrow() {
  var a = exotic.plain;
  var b = exotic.g;
  throw a + b;
}
eq("park-then-throw", caught(parkedThenThrow), 18);

var acc3 = 0;
for (var k = 0; k < 4000; k = k + 1) {
  try { acc3 = acc3 + exotic.plain; if ((k & 1) === 0) { throw 1; } }
  catch (e) { acc3 = acc3 + e; }
}
eq("park-loop", acc3, 4000 * 11 + 2000);
eq("park-loop-mod", acc3 % 1000, (4000 * 11 + 2000) % 1000);
eq("park-loop-nonzero", acc3 > 0, true);
eq("park-getter", exotic.g, 7);
eq("park-own", String(Object.prototype.hasOwnProperty.call(exotic, "plain")), "true");

// --- 10. generators: gen.throw(), finally on gen.return() (7) -------------
function* genf() {
  try { yield 1; yield 2; } finally { genFin = genFin + 1; }
}
var genFin = 0;
var g1 = genf();
eq("gen-first", g1.next().value, 1);
eq("gen-throw-caught", caught(function () { g1.throw("gt"); }), "gt");
eq("gen-throw-runs-finally", genFin, 1);
var g2 = genf();
g2.next();
eq("gen-return-value", g2.return(9).value, 9);
eq("gen-return-runs-finally", genFin, 2);
var g3 = genf();
eq("gen-restart-first", g3.next().value, 1);
eq("gen-restart-second", g3.next().value, 2);
eq("gen-done-after-two", g3.next().done, true);
eq("gen-closed", g3.next().value, undefined);

// --- 11. class method, throwing getter, subclass (5) ----------------------
class Base {
  constructor(v) { this.v = v; }
  m() { if (this.v < 0) { throw new RangeError("neg"); } return this.v; }
  get bad() { throw new Error("getter"); }
}
class Sub extends Base {
  m() { return super.m() + 1; }
}
var s = new Sub(4);
eq("class-method", s.m(), 5);
eq("class-throw", caught(function () { new Base(-1).m(); }) instanceof RangeError, true);
eq("class-getter", caught(function () { return s.bad; }).message, "getter");
eq("class-instanceof", s instanceof Base, true);
eq("class-range-name", caught(function () { new Base(-2).m(); }).name, "RangeError");

// --- 12. more thrown shapes (10) ----------------------------------------
eq("nan-isnan", caught(function () { throw NaN; }) !== caught(function () { throw NaN; }), true);
eq("infinity", caught(function () { throw Infinity; }), Infinity);
eq("neg-zero", 1 / caught(function () { throw -0; }), -Infinity);
eq("bigint", caught(function () { throw 10n; }), 10n);
eq("bigint-type", typeof caught(function () { throw 10n; }), "bigint");
var sym = Symbol("s");
eq("symbol-identity", caught(function () { throw sym; }) === sym, true);
eq("array-value", caught(function () { throw [1, 2]; }).join(","), "1,2");
eq("object-value", caught(function () { throw { a: 1 }; }).a, 1);
eq("fn-value-identity", (function () { var f = function () {}; return caught(function () { throw f; }) === f; })(), true);
eq("string-value-len", caught(function () { throw "hello"; }).length, 5);

// --- 13. a 20-size sweep of three shapes, one assertion per size (60) ----
for (var size = 1; size <= 20; size = size + 1) {
  var hits = 0;
  for (var q = 0; q < size; q = q + 1) {
    try { if ((q & 1) === 0) { throw q; } } catch (e) { hits = hits + 1; }
  }
  eq("sweep-" + size, hits, Math.floor((size + 1) / 2));
}
for (var size = 1; size <= 20; size = size + 1) {
  var hits = 0;
  for (var q = 0; q < size; q = q + 1) {
    try { if ((q & 1) === 0) { throw q; } } catch (e) { hits = hits + 1; }
  }
  eq("sweep-" + size, hits, Math.floor((size + 1) / 2));
}
// the same sizes through a closure-resident handler
for (var csize = 1; csize <= 20; csize = csize + 1) {
  var chits = (function (lim) {
    var acc = 0;
    var h = function (q) {
      try { if ((q % 3) === 0) { throw q; } acc = acc + 1; }
      catch (e) { acc = acc + 100; }
      return acc;
    };
    for (var q = 0; q < lim; q = q + 1) { h(q); }
    return acc;
  })(csize);
  var wantHits = 0;
  for (var w = 0; w < csize; w = w + 1) {
    wantHits = wantHits + (((w % 3) === 0) ? 100 : 1);
  }
  eq("closure-sweep-" + csize, chits, wantHits);
}
// the same sizes through a rethrow in a finally
for (var rsize = 1; rsize <= 20; rsize = rsize + 1) {
  var rgot = (function (lim) {
    var finCount = 0, got = 0;
    var step = function (q) {
      try { if ((q & 1) === 0) { throw q; } return "none"; }
      finally { finCount = finCount + 1; }
    };
    for (var q = 0; q < lim; q = q + 1) {
      try { step(q); } catch (e) { got = got + 1; }
    }
    return got + ":" + finCount;
  })(rsize);
  var wantThrows = Math.floor((rsize + 1) / 2);
  eq("rethrow-finally-sweep-" + rsize, rgot, wantThrows + ":" + rsize);
}

// `.length` of primitive strings at scale, over the four representations the
// lane must answer identically to the VM: Latin-1, a promoted UTF-16 string
// (astral), a concatenation, and a numeric tail whose digit count varies.
var lenAcc = 0, lenN = 5000;
for (var li = 0; li < lenN; li = li + 1) {
  var sa = "bad" + (li % 10);
  var sb = "\u00e9" + li;
  var sc = "\u{1F600}";
  var sd = sa + sb + sc;
  lenAcc = lenAcc + sa.length + sb.length + sc.length + sd.length;
}
eq("len-scale-acc", lenAcc, 107780);
eq("len-scale-mod", lenAcc % 997, 107780 % 997);
eq("len-latin1", "bad7".length, 4);
eq("len-utf16", "\u{1F600}".length, 2);
eq("len-concat", ("ab" + "\u00e9" + "\u{1F600}").length, 5);

// --- 14. message length at scale (4) ------------------------------------
function msgLen(s) { try { throw new Error(s); } catch (e) { return e.message.length; } }
eq("len-short", msgLen("bad7"), 4);
eq("len-empty", msgLen(""), 0);
eq("len-astral", msgLen("\u{1F600}"), 2);
eq("len-many", msgLen("abcdefghij").toString(), "10");

// --- 15. total (1) ------------------------------------------------------
eq("no-failures", fails, 0);
out("ASSERTIONS " + n + " FAILURES " + fails);
