// Static-read differential harness (staticread lane).
//
// Every line is `<label>=<rendered value>`, one assertion per line, so two
// engines can be compared with a plain `diff`. A throw renders as `E:<name>`.
// `P` is print (jx) or console.log (node).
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
  if (Array.isArray(v)) return "arr[" + v.map(show).join(",") + "]";
  return "obj:" + Object.prototype.toString.call(v);
}
// Full descriptor rendering: presence and value of EVERY field, so a lost
// writable/enumerable/configurable or a get/set/value mix-up cannot hide.
function desc(v) {
  if (v === undefined) return "undefined";
  var out = [];
  for (var i = 0; i < DESCF.length; i++) {
    var k = DESCF[i];
    out.push(k + ":" + (Object.prototype.hasOwnProperty.call(v, k) ? show(v[k]) : "-"));
  }
  return out.join(",");
}
var DESCF = ["value", "writable", "enumerable", "configurable", "get", "set"];
var N = 0;
function T(label, f) {
  N++;
  try { P(label + "=" + show(f())); }
  catch (e) { P(label + "=E:" + (e && e.name)); }
}
function TD(label, f) {
  N++;
  try { P(label + "=" + desc(f())); }
  catch (e) { P(label + "=E:" + (e && e.name)); }
}

// --- 1. Number predicates -------------------------------------------------
T("nii.pos", function () { return Number.isInteger(1); });
T("nii.zero", function () { return Number.isInteger(0); });
T("nii.negzero", function () { return Number.isInteger(-0); });
T("nii.frac", function () { return Number.isInteger(1.5); });
T("nii.neg", function () { return Number.isInteger(-7); });
T("nii.nan", function () { return Number.isInteger(NaN); });
T("nii.inf", function () { return Number.isInteger(Infinity); });
T("nii.ninf", function () { return Number.isInteger(-Infinity); });
T("nii.boxed", function () { return Number.isInteger(new Number(1)); });
T("nii.str", function () { return Number.isInteger("1"); });
T("nii.bool", function () { return Number.isInteger(true); });
T("nii.null", function () { return Number.isInteger(null); });
T("nii.undef", function () { return Number.isInteger(undefined); });
T("nii.noargs", function () { return Number.isInteger(); });
T("nii.3args", function () { return Number.isInteger(1, 2, 3); });
T("nii.name", function () { return Number.isInteger.name; });
T("nii.length", function () { return Number.isInteger.length; });
T("nsi.pos", function () { return Number.isSafeInteger(1); });
T("nsi.max", function () { return Number.isSafeInteger(9007199254740991); });
T("nsi.over", function () { return Number.isSafeInteger(9007199254740992); });
T("nsi.str", function () { return Number.isSafeInteger("1"); });
T("nsi.noargs", function () { return Number.isSafeInteger(); });
T("nsi.name", function () { return Number.isSafeInteger.name; });
T("nif.pos", function () { return Number.isFinite(1); });
T("nif.inf", function () { return Number.isFinite(Infinity); });
T("nif.str", function () { return Number.isFinite("1"); });
T("nif.nan", function () { return Number.isFinite(NaN); });
T("nif.noargs", function () { return Number.isFinite(); });

// --- 2. String statics ----------------------------------------------------
T("sfc.65", function () { return String.fromCharCode(65); });
T("sfc.multi", function () { return String.fromCharCode(72, 105); });
T("sfc.noargs", function () { return String.fromCharCode(); });
T("sfc.zero", function () { return String.fromCharCode(0).length; });
T("sfc.high", function () { return String.fromCharCode(0x4e2d); });
T("sfc.name", function () { return String.fromCharCode.name; });
T("sfc.length", function () { return String.fromCharCode.length; });
T("sfcp.65", function () { return String.fromCodePoint(65); });
T("sfcp.bad", function () { return String.fromCodePoint(-1); });
T("sraw.basic", function () { return String.raw({ raw: ["a", "b"] }, 1); });

// --- 3. Array statics -----------------------------------------------------
var A = [1, 2, 3];
T("aia.array", function () { return Array.isArray(A); });
T("aia.empty", function () { return Array.isArray([]); });
T("aia.obj", function () { return Array.isArray({}); });
T("aia.str", function () { return Array.isArray("ab"); });
T("aia.noargs", function () { return Array.isArray(); });
T("aia.typed", function () { return Array.isArray(new Int8Array(2)); });
T("aia.name", function () { return Array.isArray.name; });
T("aia.length", function () { return Array.isArray.length; });
T("aof.basic", function () { return Array.of(1, 2); });
T("afrom.str", function () { return Array.from("abc"); });
T("afrom.map", function () { return Array.from([1, 2], function (x) { return x * 2; }); });

// --- 4. Date / Math -------------------------------------------------------
T("dnow.type", function () { return typeof Date.now(); });
T("dnow.positive", function () { return Date.now() > 1600000000000; });
T("dnow.monotone", function () { return Date.now() <= Date.now(); });
T("dnow.name", function () { return Date.now.name; });
T("dnow.length", function () { return Date.now.length; });
T("dparse.iso", function () { return Date.parse("1970-01-01T00:00:00.000Z"); });
T("dutc.basic", function () { return Date.UTC(1970, 0, 1); });
T("mabs.neg", function () { return Math.abs(-1); });
T("mabs.float", function () { return Math.abs(-1.5); });
T("mmax.two", function () { return Math.max(1, 2); });
T("mmin.two", function () { return Math.min(1, 2); });
T("mfloor", function () { return Math.floor(1.9); });
T("mceil", function () { return Math.ceil(1.1); });
T("mround", function () { return Math.round(1.5); });
T("msqrt", function () { return Math.sqrt(9); });
T("mpow", function () { return Math.pow(2, 10); });
T("mtrunc", function () { return Math.trunc(-1.7); });
T("msign", function () { return Math.sign(-3); });
T("mpi.gt3", function () { return Math.PI > 3.14; });
T("mmax.name", function () { return Math.max.name; });

// --- 5. descriptor equality (the load-bearing check) ----------------------
TD("desc.isInteger", function () { return Object.getOwnPropertyDescriptor(Number, "isInteger"); });
TD("desc.isSafeInteger", function () { return Object.getOwnPropertyDescriptor(Number, "isSafeInteger"); });
TD("desc.isFinite", function () { return Object.getOwnPropertyDescriptor(Number, "isFinite"); });
TD("desc.fromCharCode", function () { return Object.getOwnPropertyDescriptor(String, "fromCharCode"); });
TD("desc.isArray", function () { return Object.getOwnPropertyDescriptor(Array, "isArray"); });
TD("desc.now", function () { return Object.getOwnPropertyDescriptor(Date, "now"); });
TD("desc.abs", function () { return Object.getOwnPropertyDescriptor(Math, "abs"); });
TD("desc.Number.epsilon", function () { return Object.getOwnPropertyDescriptor(Number, "EPSILON"); });
TD("desc.Number.prototype", function () { return Object.getOwnPropertyDescriptor(Number, "prototype"); });
TD("desc.Number.length", function () { return Object.getOwnPropertyDescriptor(Number, "length"); });
TD("desc.species", function () { return Object.getOwnPropertyDescriptor(Array, Symbol.species); });
TD("desc.int8.bpe", function () { return Object.getOwnPropertyDescriptor(Int8Array, "BYTES_PER_ELEMENT"); });
TD("desc.missing", function () { return Object.getOwnPropertyDescriptor(Number, "notAThing"); });
T("desc.keys.isInteger", function () {
  var d = Object.getOwnPropertyDescriptor(Number, "isInteger");
  return Object.keys(d);
});
T("desc.value.identity", function () {
  return Object.getOwnPropertyDescriptor(Number, "isInteger").value === Number.isInteger;
});
T("desc.enum.false", function () {
  return Object.getOwnPropertyDescriptor(Number, "isInteger").enumerable;
});
T("desc.writable.true", function () {
  return Object.getOwnPropertyDescriptor(Number, "isInteger").writable;
});
T("desc.config.true", function () {
  return Object.getOwnPropertyDescriptor(Number, "isInteger").configurable;
});

// --- 6. own-key surfaces --------------------------------------------------
T("keys.Number", function () { return Object.keys(Number); });
T("names.Number.has", function () { return Object.getOwnPropertyNames(Number).indexOf("isInteger") >= 0; });
T("names.Number.length", function () { return Object.getOwnPropertyNames(Number).length; });
T("keys.Number.length", function () { return Object.keys(Number).length; });
T("hasown.isInteger", function () { return Object.prototype.hasOwnProperty.call(Number, "isInteger"); });
T("hasown.missing", function () { return Object.prototype.hasOwnProperty.call(Number, "notAThing"); });
T("hasown.expando_before", function () { return Object.prototype.hasOwnProperty.call(Number, "zzz"); });
T("inop.isInteger", function () { return "isInteger" in Number; });
T("inop.missing", function () { return "notAThing" in Number; });
T("inop.proto", function () { return "call" in Number; });
T("reflect.has.yes", function () { return Reflect.has(Number, "isInteger"); });
T("reflect.has.no", function () { return Reflect.has(Number, "notAThing"); });
T("reflect.has.inherited", function () { return Reflect.has(Number, "apply"); });
T("propisenum.isInteger", function () { return Number.propertyIsEnumerable("isInteger"); });
T("propisenum.length", function () { return Number.propertyIsEnumerable("length"); });

// --- 7. accessor / symbol-keyed reads ------------------------------------
T("species.Array", function () { return Array[Symbol.species] === Array; });
T("species.ArrayBuffer", function () { return ArrayBuffer[Symbol.species] === ArrayBuffer; });
T("species.Map", function () { return Map[Symbol.species] === Map; });
T("species.Promise", function () { return Promise[Symbol.species] === Promise; });
T("species.RegExp", function () { return RegExp[Symbol.species] === RegExp; });
T("species.typed", function () { return Int8Array[Symbol.species] === Int8Array; });
T("species.isAccessor", function () {
  var d = Object.getOwnPropertyDescriptor(Array, Symbol.species);
  return typeof d.get === "function" && d.set === undefined && d.enumerable === false;
});
T("symbol.iterator.type", function () { return typeof Array[Symbol.iterator]; });
T("symbol.concatspread", function () { return Array[Symbol.isConcatSpreadable]; });
T("symbol.tostringtag", function () { return Array[Symbol.toStringTag]; });
T("symbol.for.species", function () { return Symbol.for("x") === Symbol.for("x"); });

// --- 8. mutation: patched / deleted / redefined / frozen -----------------
T("patch.value.read", function () {
  var old = Number.isInteger;
  Number.isInteger = function () { return "patched"; };
  var r = Number.isInteger(1);
  Number.isInteger = old;
  return r;
});
T("patch.value.restored", function () { return Number.isInteger(1); });
T("patch.descriptor.after", function () {
  var d = Object.getOwnPropertyDescriptor(Number, "isInteger");
  return [typeof d.value, d.writable, d.enumerable, d.configurable];
});
T("patch.getter.read", function () {
  var old = Number.isInteger;
  Object.defineProperty(Number, "isInteger", { get: function () { return "viaGetter"; }, configurable: true });
  var r = Number.isInteger;
  Object.defineProperty(Number, "isInteger", { value: old, writable: true, enumerable: false, configurable: true });
  return r;
});
T("patch.getter.restored", function () { return Number.isInteger(1); });
T("delete.read", function () {
  var old = Number.isInteger;
  var ok = delete Number.isInteger;
  var after = Number.isInteger;
  var had = Object.prototype.hasOwnProperty.call(Number, "isInteger");
  Object.defineProperty(Number, "isInteger", { value: old, writable: true, enumerable: false, configurable: true });
  return [ok, after, had];
});
T("delete.restored", function () { return Number.isInteger(1); });
T("expando.array.read", function () {
  Array.zz = 41;
  var v = Array.zz;
  delete Array.zz;
  return v;
});
T("expando.array.gone", function () { return Array.zz; });
T("expando.number.has", function () {
  Number.qq = 1;
  var r = Object.prototype.hasOwnProperty.call(Number, "qq");
  delete Number.qq;
  return r;
});
T("expando.define", function () {
  Object.defineProperty(Number, "dd", { value: 5, writable: true, enumerable: true, configurable: true });
  var v = Number.dd;
  delete Number.dd;
  return v;
});
T("expando.accessor", function () {
  Object.defineProperty(Number, "gg", { get: function () { return 9; }, configurable: true });
  var v = Number.gg;
  delete Number.gg;
  return v;
});
T("freeze.then.read", function () {
  Object.freeze(Number);
  var v = Number.isInteger(1);
  return v;
});
T("freeze.write.throws", function () {
  try { Number.isInteger = 1; return "no-throw"; } catch (e) { return e.name; }
});
T("freeze.hasown", function () { return Object.prototype.hasOwnProperty.call(Number, "isInteger"); });

// --- 9. first-class use, call/apply, callable identity -------------------
T("value.pass", function () { var f = Number.isInteger; return f(1); });
T("value.array", function () { return [Number.isInteger][0](2); });
T("value.call.null", function () { return Number.isInteger.call(null, 1); });
T("value.call.undefined", function () { return Number.isInteger.call(undefined, 1); });
T("value.call.obj", function () { return Number.isInteger.call({}, 1); });
T("value.apply", function () { return Number.isInteger.apply(null, [1]); });
T("value.bind", function () { return Number.isInteger.bind(null)(1); });
T("value.call.call", function () { return Number.isInteger.call.call(Number.isInteger, null, 1); });
T("value.identity", function () { var f = Number.isInteger; return f === Number.isInteger; });
T("value.tostring", function () { return Function.prototype.toString.call(Number.isInteger).indexOf("isInteger") >= 0; });
T("value.detached.method", function () {
  var f = Number.isInteger;
  var r = f(3);
  return r;
});
T("value.as.later", function () {
  var f = Number.isInteger;
  var r = 0;
  for (var i = 0; i < 3; i++) { if (f(i)) r++; }
  return r;
});

// --- 10. indirect / aliased receivers ------------------------------------
T("alias.Number", function () { var NB = Number; return NB.isInteger(1); });
T("alias.fn", function () { function h(x) { return Number.isInteger(x); } return h(1); });
T("alias.String", function () { var S = String; return S.fromCharCode(65); });
T("alias.Array", function () { var AR = Array; return AR.isArray(A); });
T("this.binding.read", function () { return Number["isInteger"](1); });
T("computed.key", function () { var k = "isInteger"; return Number[k](1); });

// --- 11. globals and other namespaces ------------------------------------
T("parseInt.basic", function () { return parseInt("42"); });
T("parseInt.radix16", function () { return parseInt("ff", 16); });
T("parseFloat.basic", function () { return parseFloat("1.5"); });
T("isNaN.basic", function () { return isNaN("x"); });
T("isFinite.g.basic", function () { return isFinite("1"); });
T("obj.keys", function () { return Object.keys({ a: 1, b: 2 }); });
T("obj.hasOwn", function () { return Object.hasOwn(Number, "isInteger"); });
T("obj.hasOwn.no", function () { return Object.hasOwn(Number, "notAThing"); });
T("obj.assign.copy", function () { return Object.assign({}, { a: 1 }).a; });
T("obj.freeze.empty", function () { return Object.isFrozen(Object.freeze({})); });
T("reflect.ownKeys.Number.has", function () {
  var ks = Reflect.ownKeys(Number);
  return ks.indexOf("isInteger") >= 0;
});
T("json.roundtrip", function () { return JSON.parse(JSON.stringify({ a: [1, 2] })).a[1]; });
T("math.namespace.type", function () { return typeof Math.abs; });
T("bigint.asIntN", function () { return BigInt.asIntN(8, 300n).toString(); });

// --- 12. Proxy receivers must still trap ---------------------------------
T("proxy.get.trap", function () {
  var hits = 0;
  var p = new Proxy(Number, { get: function (t, k, r) { hits++; return k === "isInteger" ? function () { return "proxied"; } : undefined; } });
  var v = p.isInteger(1);
  return [v, hits > 0];
});
T("proxy.has.trap", function () {
  var hits = 0;
  var p = new Proxy({}, { has: function (t, k) { hits++; return true; } });
  return ["isInteger" in p, hits];
});
T("proxy.gopd.trap", function () {
  var hits = 0;
  var p = new Proxy({}, { getOwnPropertyDescriptor: function (t, k) { hits++; return undefined; } });
  return [Object.getOwnPropertyDescriptor(p, "any"), hits];
});

// --- 13. for-in / entries over a builtin with an expando ----------------
T("forin.builtin.expando", function () {
  Array.e1 = 1; Array.e2 = 2;
  var seen = [];
  for (var k in Array) { if (k === "e1" || k === "e2") seen.push(k); }
  delete Array.e1; delete Array.e2;
  seen.sort();
  return seen;
});
T("entries.builtin.expando", function () {
  Number.m1 = 1;
  var seen = [];
  var es = Object.entries(Number);
  for (var i = 0; i < es.length; i++) { if (es[i][0] === "m1") seen.push(es[i][1]); }
  delete Number.m1;
  return seen;
});

P("assertions=" + N);
