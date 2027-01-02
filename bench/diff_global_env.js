// Global-environment binding semantics: exactly the reads the new fast path
// answers, plus every way they can be shadowed or invalidated.
if (typeof print === "undefined") { var print = console.log; }

var out = [];
function p() { out.push(Array.prototype.join.call(arguments, " ")); }
function tag(label, f) { try { p(label, String(f())); } catch (e) { p(label, "THROW", e.constructor.name); } }

// ---- plain global var/function reads ---------------------------------
var gv = 11;
function gf() { return 22; }
function readBoth() { return gv + "/" + gf(); }
tag("plain", readBoth);
gv = 33;
tag("after write", readBoth);

// ---- delete a global binding -----------------------------------------
var del = 1;
delete globalThis.del;
tag("after delete", function () { return typeof del; });

// ---- TDZ for a top-level let -----------------------------------------
tag("tdz-before", function () { return usable; });
let usable = 5;
tag("tdz-after", function () { return usable; });

// ---- const -----------------------------------------------------------
const KC = 7;
tag("const", function () { return KC; });

// ---- local shadowing -------------------------------------------------
function shadow() { var gv = 99; return gv; }
tag("shadow local", shadow);
tag("global intact", function () { return gv; });
function shadowLet() { let gv = 88; return gv; }
tag("shadow let", shadowLet);

// ---- with(globalThis) priority + unscopables -------------------------
tag("with global own", function () { with (globalThis) { return gv; } });
tag("with global missing", function () { with (globalThis) { return gf(); } });
tag("with other obj", function () {
  var o = { a: 1 };
  with (o) { return a + gv; }
});
tag("with unscopables blocks the with-object only", function () {
  var o = { q: 1 };
  o[Symbol.unscopables] = { q: true };
  with (o) { return (typeof q) + "/" + gv; }
});

// ---- global function rebound at runtime ------------------------------
function rebound() { return "first"; }
tag("rebound 1", rebound);
var rebound = function () { return "second"; };
tag("rebound 2", rebound);

// ---- eval creating a global binding ----------------------------------
function evalGlobal() { eval("var fromEval = 44;"); return fromEval; }
tag("eval global", evalGlobal);

// ---- inherited property through the global record -------------------
Object.prototype.inheritedThroughGlobal = 55;
tag("inherited", function () { return typeof inheritedThroughGlobal; });
delete Object.prototype.inheritedThroughGlobal;

// ---- a getter on the global object (jx may refuse to install it) -----
tag("global getter install", function () {
  var target = 1;
  Object.defineProperty(globalThis, "target", { get: function () { return 42; }, configurable: true });
  return target;
});

// ---- global holding undefined / null / object ------------------------
var undefGlobal;
tag("undefined global", function () { return String(undefGlobal) + "/" + (undefGlobal === undefined); });
var nullGlobal = null;
tag("null global", function () { return String(nullGlobal); });
var objGlobal = { k: 1 };
tag("object global", function () { return objGlobal.k; });

// ---- a global read inside a nested closure (2-hop chain) -------------
function outer() { var inner = 3; return function () { return inner + gv; }; }
tag("nested closure", outer());

// ---- recursion through global names ---------------------------------
function rec(n) { return n <= 0 ? "done" : rec(n - 1); }
tag("recursion", function () { return rec(20); });

for (var i = 0; i < out.length; i++) print(out[i]);
