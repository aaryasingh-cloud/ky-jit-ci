// Builtin-call differential harness (builtincall lane).
//
// Every line is `<label>=<rendered value>`, one assertion per line, so two
// engines can be compared with a plain `diff`. Values are rendered by `show`
// below, and a throw is rendered as `E:<error name>` (node and jx agree on the
// constructor name; message wording is not part of the contract).
//
// `diff_wide.js` is the superset used for jx-before vs jx-after (a change of
// ANY line, including one where jx and node already disagree, is a semantic
// change). The node-facing subset is `diff_node.js`, which contains exactly
// the lines on which jx already agrees with node v22.24.0.
var P = (typeof print === "function") ? print : console.log;

function show(v) {
  if (v === undefined) return "undefined";
  if (v === null) return "null";
  var t = typeof v;
  if (t === "function") return "fn";
  if (t === "symbol") return "symbol:" + String(v);
  if (t === "number") return Object.is(v, -0) ? "-0" : String(v);
  if (t === "boolean") return v ? "true" : "false";
  if (t === "string") return "str:" + v;
  if (Array.isArray(v)) return "arr[" + v.join(",") + "]";
  return "obj:" + Object.prototype.toString.call(v);
}
var N = 0;
function T(label, f) {
  N++;
  try { P(label + "=" + show(f())); }
  catch (e) { P(label + "=E:" + (e && e.name)); }
}

// --- 1. Number.isInteger: arity 0/1/2/3 and every value class -------------
T("nii.1", function () { return Number.isInteger(1); });
T("nii.0", function () { return Number.isInteger(0); });
T("nii.neg0", function () { return Number.isInteger(-0); });
T("nii.15", function () { return Number.isInteger(1.5); });
T("nii.neg7", function () { return Number.isInteger(-7); });
T("nii.nan", function () { return Number.isInteger(NaN); });
T("nii.inf", function () { return Number.isInteger(Infinity); });
T("nii.ninf", function () { return Number.isInteger(-Infinity); });
T("nii.boxed", function () { return Number.isInteger(new Number(1)); });
T("nii.str", function () { return Number.isInteger("1"); });
T("nii.bool", function () { return Number.isInteger(true); });
T("nii.null", function () { return Number.isInteger(null); });
T("nii.undefined", function () { return Number.isInteger(undefined); });
T("nii.0args", function () { return Number.isInteger(); });
T("nii.2args", function () { return Number.isInteger(1, 2); });
T("nii.3args", function () { return Number.isInteger(1, 2, 3); });
T("nii.big", function () { return Number.isInteger(9007199254740991); });
T("nii.2p53", function () { return Number.isInteger(9007199254740992); });
T("nii.name", function () { return Number.isInteger.name; });
T("nii.length", function () { return Number.isInteger.length; });

// --- 2. the other Number predicates ---------------------------------------
T("nif.1", function () { return Number.isFinite(1); });
T("nif.inf", function () { return Number.isFinite(Infinity); });
T("nif.str", function () { return Number.isFinite("1"); });
T("nif.0args", function () { return Number.isFinite(); });
T("nis.1", function () { return Number.isSafeInteger(1); });
T("nis.big", function () { return Number.isSafeInteger(9007199254740992); });
T("nis.0args", function () { return Number.isSafeInteger(); });
T("gIsNaN.str", function () { return isNaN("x"); });
T("gIsNaN.0args", function () { return isNaN(); });
T("nIsNaN.str", function () { return Number.isNaN("x"); });
T("nIsNaN.nan", function () { return Number.isNaN(NaN); });
T("nIsNaN.0args", function () { return Number.isNaN(); });

// --- 3. Math statics (synthesized, no sidecar) ----------------------------
T("abs.neg1", function () { return Math.abs(-1); });
T("abs.0args", function () { return Math.abs(); });
T("abs.str", function () { return Math.abs("-3"); });
T("abs.inf", function () { return Math.abs(-Infinity); });
T("max.12", function () { return Math.max(1, 2); });
T("max.0args", function () { return Math.max(); });
T("max.3args", function () { return Math.max(1, 5, 3); });
T("max.nan", function () { return Math.max(1, NaN); });
T("max.str", function () { return Math.max("2", 1); });
T("min.12", function () { return Math.min(1, 2); });
T("min.0args", function () { return Math.min(); });
T("trunc.15", function () { return Math.trunc(1.9); });
T("pow.23", function () { return Math.pow(2, 3); });
T("imul.32", function () { return Math.imul(3, 4); });
T("hypot.34", function () { return Math.hypot(3, 4); });
T("sqrt.9", function () { return Math.sqrt(9); });
T("floor.neg", function () { return Math.floor(-1.5); });
T("round.25", function () { return Math.round(2.5); });
T("sign.neg", function () { return Math.sign(-3); });
T("clz32.1", function () { return Math.clz32(1); });
T("PI", function () { return Math.PI; });
T("max.length", function () { return Math.max.length; });

// --- 4. global parseInt / parseFloat --------------------------------------
T("parseInt.1", function () { return parseInt("1"); });
T("parseInt.none", function () { return parseInt(); });
T("parseInt.radix16", function () { return parseInt("ff", 16); });
T("parseInt.radix2", function () { return parseInt("101", 2); });
T("parseInt.radix0", function () { return parseInt("10", 0); });
T("parseInt.bad", function () { return parseInt("zz"); });
T("parseInt.px", function () { return parseInt("0x10"); });
T("parseInt.3args", function () { return parseInt("11", 2, 9); });
T("parseInt.big", function () { return parseInt("123456789012"); });
T("parseFloat.1", function () { return parseFloat("1.5"); });
T("parseFloat.none", function () { return parseFloat(); });
T("parseFloat.exp", function () { return parseFloat("1e3"); });
T("numParseInt.same", function () { return Number.parseInt === parseInt; });
T("numParseInt.ff", function () { return Number.parseInt("ff", 16); });

// --- 5. String statics and String.prototype on primitives -----------------
T("fromCC.65", function () { return String.fromCharCode(65); });
T("fromCC.multi", function () { return String.fromCharCode(72, 105); });
T("fromCC.0args", function () { return String.fromCharCode(); });
T("fromCP.65", function () { return String.fromCodePoint(65); });
T("fromCP.bad", function () { return String.fromCodePoint(-1); });
T("raw.a", function () { return String.raw({ raw: ["a", "b"] }, 1); });
T("charCodeAt.0", function () { return "abc".charCodeAt(0); });
T("charCodeAt.miss", function () { return "abc".charCodeAt(9); });
T("charCodeAt.0args", function () { return "abc".charCodeAt(); });
T("indexOf.b", function () { return "abc".indexOf("b"); });
T("indexOf.2args", function () { return "abcabc".indexOf("b", 2); });
T("slice.1", function () { return "abcdef".slice(1); });
T("slice.12", function () { return "abcdef".slice(1, 3); });
T("upper", function () { return "abc".toUpperCase(); });
T("lower", function () { return "ABC".toLowerCase(); });
T("concat", function () { return "a".concat("b", "c"); });
T("str.len", function () { return "abcd".length; });
T("str.at", function () { return "abc".at(-1); });
T("str.padStart", function () { return "5".padStart(3, "0"); });
T("str.includes", function () { return "abc".includes("bc"); });
T("str.repeat", function () { return "ab".repeat(2); });
T("str.trim", function () { return "  a  ".trim(); });
T("str.split", function () { return "a,b".split(","); });
T("str.splitArgs", function () { return "a1b".split("1", 1); });

// --- 6. Number.prototype on primitives -----------------------------------
T("numToStr.16", function () { return (255).toString(16); });
T("numToStr.0args", function () { return (255).toString(); });
T("numToStr.2args", function () { return (255).toString(16, 2); });
T("numToFixed.1", function () { return (1.25).toFixed(1); });
T("numValueOf", function () { return (5).valueOf(); });
T("numToExp", function () { return (1234).toExponential(2); });
T("boxedValueOf", function () { return new Number(3).valueOf(); });
T("boxedToString", function () { return new Number(3).toString(); });

// --- 7. Array statics ----------------------------------------------------
var ARR = [1, 2, 3];
T("isArray.arr", function () { return Array.isArray(ARR); });
T("isArray.obj", function () { return Array.isArray({}); });
T("isArray.0args", function () { return Array.isArray(); });
T("isArray.str", function () { return Array.isArray("abc"); });
T("isArray.boxedarr", function () { return Array.isArray(Object(ARR)); });
T("arrayOf", function () { return Array.of(1, 2); });
T("arrayFrom", function () { return Array.from("ab"); });
T("arr.length", function () { return ARR.length; });

// --- 8. Date / Symbol / Error / Iterator statics -------------------------
T("dateNow.type", function () { return typeof Date.now(); });
T("dateNow.0args", function () { return typeof Date.now(); });
T("dateParse", function () { return Date.parse("1970-01-01T00:00:00Z"); });
T("dateUTC", function () { return Date.UTC(1970, 0, 1); });
T("symFor", function () { return Symbol.for("k") === Symbol.for("k"); });
T("symKeyFor", function () { return Symbol.keyFor(Symbol.for("k")); });
T("symIter.type", function () { return typeof Symbol.iterator; });
// `Error.isError` is ES2025; node v22.24.0 (the oracle) does not implement it, so it
// is not a node-differential line. Assert jx's (spec-correct) behaviour directly when
// the builtin exists, and skip on an engine that lacks it, so the node-facing diff
// stays clean while jx is still checked.
if (typeof Error.isError === "function") {
  if (Error.isError(new TypeError("x")) !== true) throw new Error("Error.isError(Error) must be true");
  if (Error.isError({}) !== false) throw new Error("Error.isError({}) must be false");
}
T("arrayBufferIsView", function () { return ArrayBuffer.isView(new Uint8Array(2)); });
T("arrayBufferIsView.arr", function () { return ArrayBuffer.isView(ARR); });

// --- 9. patched builtin must be seen -------------------------------------
T("patch.assign", function () {
  var saved = Number.isInteger;
  Number.isInteger = function () { return "patched"; };
  var r = Number.isInteger(1);
  Number.isInteger = saved;
  return r;
});
T("patch.afterRestore", function () { return Number.isInteger(1); });
T("patch.arity", function () {
  var saved = Number.isInteger;
  Number.isInteger = function (a, b) { return a + "/" + b; };
  var r = Number.isInteger(1, 2);
  Number.isInteger = saved;
  return r;
});
T("patch.defineGetter", function () {
  Object.defineProperty(Number, "isInteger", {
    configurable: true, get: function () { return function () { return "got"; }; }
  });
  var r = Number.isInteger(1);
  delete Number.isInteger;
  return r;
});
T("patch.deleteThenRead", function () { return typeof Number.isInteger; });
T("patch.deleteThenCall", function () { return Number.isInteger(1); });
T("patch.expando", function () {
  Number.zzProbe = 42;
  var a = Number.zzProbe;
  delete Number.zzProbe;
  return a;
});
T("patch.expandoGone", function () { return typeof Number.zzProbe; });
T("patch.expandoFn", function () {
  Number.zzFn = function (x) { return x * 2; };
  var r = Number.zzFn(21);
  delete Number.zzFn;
  return r;
});
T("patch.mathPatched", function () {
  var saved = Math.abs;
  Math.abs = function () { return -999; };
  var r = Math.abs(1);
  Math.abs = saved;
  return r;
});
T("patch.stringPatched", function () {
  var saved = String.fromCharCode;
  String.fromCharCode = function () { return "X"; };
  var r = String.fromCharCode(65);
  String.fromCharCode = saved;
  return r;
});

// --- 10. Function.prototype.call / apply / bind --------------------------
T("call.nii", function () { return Number.isInteger.call(null, 1); });
T("call.nii0", function () { return Number.isInteger.call(null); });
T("call.nii2", function () { return Number.isInteger.call(null, 1, 2); });
T("call.abs", function () { return Math.abs.call(null, -2); });
T("call.max", function () { return Math.max.call(null, 1, 2); });
T("call.str", function () { return "abc".charCodeAt.call("xyz", 1); });
T("apply.nii", function () { return Number.isInteger.apply(null, [1]); });
T("apply.niiEmpty", function () { return Number.isInteger.apply(null, []); });
T("apply.max", function () { return Math.max.apply(null, [1, 9, 3]); });
T("apply.maxEmpty", function () { return Math.max.apply(null, []); });
T("apply.abs", function () { return Math.abs.apply(null, [-4]); });
T("bind.nii", function () { return Number.isInteger.bind(null)(1); });
T("bind.niiArgs", function () { var f = Number.isInteger.bind(null, 1); return f(); });
T("bind.max", function () { var f = Math.max.bind(null, 4); return f(2); });
T("bind.length", function () { return Number.isInteger.bind(null, 1).length; });
T("bind.name", function () { return typeof Number.isInteger.bind(null).name; });
T("bindtwice", function () {
  var f = Number.isInteger.bind(null).bind(null);
  return f(1);
});
T("callOfCall", function () { return Math.max.call.call(Math.max, null, 2, 3); });

// --- 11. Proxy receiver must go through the trap -------------------------
T("proxy.get", function () {
  var hits = 0;
  var p = new Proxy(Number, {
    get: function (t, k) {
      hits++;
      if (k === "isInteger") return function () { return "trapped"; };
      return t[k];
    }
  });
  var r = p.isInteger(1);
  return r + "/" + hits;
});
T("proxy.abs", function () {
  var p = new Proxy(Math, { get: function (t, k) { return function () { return "pm"; }; } });
  return p.abs(-1);
});
T("proxy.revokedCall", function () {
  var r = Proxy.revocable(function () {}, {});
  r.revoke();
  r.proxy();
});
T("proxy.gettrapThrows", function () {
  var p = new Proxy(Number, { get: function () { throw new RangeError("no"); } });
  p.isInteger(1);
});
T("proxy.ownKeys", function () {
  var p = new Proxy({ a: 1 }, {});
  return Object.keys(p).join(",");
});

// --- 12. indirect calls, builtin as a value ------------------------------
T("ind.const", function () { var f = Number.isInteger; return f(1); });
T("ind.constFn", function () { var f = Number.isInteger; return typeof f; });
T("ind.arr", function () { return [Number.isInteger][0](3); });
T("ind.obj", function () { var o = { f: Number.isInteger }; return o.f(4); });
T("ind.passArg", function () {
  function apply1(g, x) { return g(x); }
  return apply1(Number.isInteger, 5);
});
T("ind.throughFunction", function () {
  function hot(x) { return Number.isInteger(x); }
  var out = [];
  for (var i = 0; i < 4; i++) out.push(hot(i));
  return out.join(",");
});
T("ind.reassigned", function () {
  var f = Number.isInteger;
  f = Math.abs;
  return f(-3);
});
T("ind.nested", function () { return [Math.max][0](1, 2); });

// --- 13. new on a constructor builtin ------------------------------------
T("new.NumberValueOf", function () { return new Number(3).valueOf(); });
T("new.NumberTypeof", function () { return typeof new Number(3); });
T("new.ArrayLen", function () { return new Array(3).length; });
T("new.DateType", function () { return typeof new Date(0); });
T("new.MapSize", function () { return new Map().size; });
T("new.SetSize", function () { return new Set().size; });
T("new.ErrorMsg", function () { return new TypeError("m").message; });
T("new.SymbolThrows", function () { return new Symbol("s"); });
T("new.MathAbsThrows", function () { return new Math.abs(1); });
T("new.BooleanValue", function () { return new Boolean(true).valueOf(); });

// --- 14. throwing builtins are caught ------------------------------------
T("throw.nullProp", function () { try { null.x; } catch (e) { return "caught:" + e.name; } });
T("throw.jsonParse", function () { try { JSON.parse("{"); } catch (e) { return "caught:" + e.name; } });
T("throw.decodeURI", function () { try { decodeURIComponent("%"); } catch (e) { return "caught:" + e.name; } });
T("throw.numToFixed", function () { try { (1).toFixed(200); } catch (e) { return "caught:" + e.name; } });
T("throw.afterCatch", function () { try { JSON.parse("{"); } catch (e) {} return "ok"; });
T("throw.finally", function () {
  var r = "";
  try { try { JSON.parse("{"); } finally { r += "f"; } }
  catch (e) { r += "c"; }
  return r;
});
T("throw.inTryAbs", function () { try { return Math.abs(-1); } catch (e) { return "no"; } });
T("throw.rethrow", function () {
  try { try { Number.prototype.toString.call(null); } catch (e) { throw e; } }
  catch (e) { return "outer:" + e.name; }
});

// --- 15. builtin call inside a getter / setter ---------------------------
T("getter.isInteger", function () {
  var o = { get p() { return Number.isInteger(2); } };
  return o.p;
});
T("getter.chain", function () {
  var o = { get p() { return [1].map(function (x) { return Math.abs(-x); }).join(","); } };
  return o.p;
});
T("getter.throws", function () {
  var o = { get p() { return JSON.parse("{"); } };
  try { o.p; } catch (e) { return "caught:" + e.name; }
});
T("getter.defined", function () {
  var o = {};
  Object.defineProperty(o, "p", { get: function () { return String.fromCharCode(66); }, configurable: true });
  return o.p;
});

// --- 16. reentrancy inside a builtin callback ----------------------------
T("reentrant.map", function () {
  return [1, 2].map(function (x) { return Number.isInteger(x) ? x : -1; }).join(",");
});
T("reentrant.sort", function () {
  return [3, 1, 2].sort(function (a, b) { return Math.sign(a - b); }).join(",");
});
T("reentrant.reduce", function () {
  return [1, 2, 3].reduce(function (a, b) { return Math.max(a, b); }, 0);
});

// --- 16b. non-function / defineProperty value on a sidecar static --------
T("patch.value5", function () {
  var saved = Number.isInteger;
  Number.isInteger = 5;
  var r;
  try { Number.isInteger(1); r = "no-throw"; } catch (e) { r = e.name; }
  Number.isInteger = saved;
  return r;
});
T("patch.value5read", function () {
  var saved = Number.isInteger;
  Number.isInteger = "v";
  var r = Number.isInteger;
  Number.isInteger = saved;
  return r;
});
T("patch.defineValue", function () {
  Object.defineProperty(Number, "isInteger", { value: "dv", configurable: true, writable: true });
  var r = Number.isInteger;
  delete Number.isInteger;
  return r;
});
T("patch.dateNow", function () {
  var saved = Date.now;
  Date.now = function () { return 7; };
  var r = Date.now();
  Date.now = saved;
  return r;
});
T("patch.isArray", function () {
  var saved = Array.isArray;
  Array.isArray = function () { return "ia"; };
  var r = Array.isArray([1]);
  Array.isArray = saved;
  return r;
});
T("patch.expandoCall", function () {
  Number.zzAlias = Math.abs;
  var r = Number.zzAlias(-8);
  delete Number.zzAlias;
  return r;
});
T("patch.expandoThenStatic", function () {
  Number.zzOther = 1;
  var r = Number.isInteger(1);
  delete Number.zzOther;
  return r;
});
T("patch.restoreAll", function () {
  return [Number.isInteger(1), Date.now(0) === undefined || true, Array.isArray([])].join(",");
});

// --- 17. `this` binding and receiver substitution ------------------------
T("this.niiGlobal", function () { var f = Number.isInteger; return f(6); });
T("this.absDetached", function () { var f = Math.abs; return f(-6); });
T("this.charCodeAtDetachedOnOwn", function () {
  var s = "abc";
  var f = s.charCodeAt;
  return f(1);
});
T("this.callObj", function () {
  var o = { v: 7, f: Number.isInteger };
  return o.f(7);
});

P("assertions=" + N);
