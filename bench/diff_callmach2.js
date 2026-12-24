// Differential corpus for the CALL-MACHINERY allocations this lane changes:
// the `arguments` object (`vm_make_arguments`) and closure creation
// (`vm_closure_env` / `ClosureMeta`). Every line is a pure function of
// ECMAScript semantics, so node is an oracle for it.
//
// Run:  node bench/diff_callmach2.js   |  jx --tier=vm-only bench/diff_callmach2.js
// Then diff the two outputs (see run_gates.sh / verify.sh in the lane notes).
//
// Coverage: arity 0..5 plus extra/missing args; `arguments` identity, length,
// indexed access, mutation, `delete`, enumeration order, own-property names,
// the iterator key, JSON, sloppy parameter<->arguments ALIASING vs strict
// non-aliasing, `arguments.callee` (sloppy = function, strict = TypeError),
// `arguments` in arrow (lexical binding) vs method; closure creation (named,
// anonymous, arrow, method, in a loop, in a closure, generator, async,
// class methods, `new`-only constructors) with name/length/prototype/
// own-property shapes; call/apply/bind `this` of every kind; spread; default/
// rest/destructured parameters; throw through 3 frames with try/finally;
// generator resumed twice; async awaited; constructor returning object vs
// primitive; super() in a derived class; Proxy `apply` trap count; argument
// expression side-effect order and count; eval in a callee.

function out(label, value) { print(label + " " + String(value)); }
function list(a) {
  var s = [];
  for (var i = 0; i < a.length; i++) s.push(String(a[i]));
  return "[" + s.join(",") + "]";
}
function names(o) {
  var n = Object.getOwnPropertyNames(o);
  return "[" + n.join(",") + "]";
}

// ---------------------------------------------------------------- arity 0..5
function a0() { return arguments.length; }
function a1(x) { return x + "/" + arguments.length; }
function a2(x, y) { return x + "/" + y + "/" + arguments.length; }
function a5(a, b, c, d, e) { return list(arguments); }
out("a0()", a0());
out("a2(1)", a2(1));
out("a2(1,2)", a2(1, 2));
out("a2(1,2,3)", a2(1, 2, 3));
out("a2(1,2,3,4,5)", a2(1, 2, 3, 4, 5));
out("a5", a5(1, 2, 3, 4, 5));
out("a5 extra", a5(1, 2, 3, 4, 5, 6, 7));
out("a5 missing", a5());

// ------------------------------------------------- arguments: identity/shape
function ids() {
  return arguments === arguments
    ? "same"
    : "different";
}
out("arguments identity", ids(1, 2));
function shape() {
  return names(arguments) + " " + list(Object.keys(arguments));
}
out("arguments names", shape(7, 8));
out("arguments empty", shape());
out("arguments undefined value", list((function () { return arguments; })(undefined, undefined)));
out("arguments json", JSON.stringify((function () { return arguments; })(1, "x", null)));
out("arguments spread into array", list(Array.prototype.slice.call((function () { return arguments; })(1, 2, 3))));
out("arguments iterated", list(Array.from((function () { return arguments; })(4, 5, 6))));
out("arguments typeof", typeof (function () { return arguments; })());

// -------------------------------------- arguments length after index mutation
function lenAfterDelete() {
  var a = arguments;
  delete a[1];
  return a.length + "/" + (1 in a) + "/" + list(a);
}
out("arguments delete", lenAfterDelete(1, 2, 3));

// -------------------------------------------- sloppy parameter<->arguments alias
function sloppyAlias(x) {
  arguments[0] = 99;
  var viaArgs = x;
  x = 42;
  return viaArgs + "/" + arguments[0];
}
out("sloppy alias", sloppyAlias(1));

function sloppyAlias2(x, y) {
  x = 7;
  arguments[1] = 8;
  return arguments[0] + "/" + y + "/" + arguments.length;
}
out("sloppy alias 2", sloppyAlias2(1, 2));

function sloppyMissing() {
  // No parameter for index 2: no mapping is created for it.
  return arguments.length + "/" + arguments[2];
}
out("sloppy extra arg", sloppyMissing(1, 2, 3));

function strictAlias(x) {
  "use strict";
  arguments[0] = 99;
  var viaArgs = arguments[0];
  x = 42;
  return viaArgs + "/" + x;
}
out("strict no alias", strictAlias(1));

function strictLen(x) {
  "use strict";
  delete arguments[0];
  return arguments.length + "/" + arguments[0];
}
out("strict delete", strictLen(5));

// ------------------------------------------------------------- arguments.callee
function calleeSloppy() { return typeof arguments.callee; }
out("callee sloppy", calleeSloppy());
function calleeStrict() {
  "use strict";
  try { return typeof arguments.callee; } catch (e) { return "TypeError: " + e.name; }
}
out("callee strict", calleeStrict());
function setCalleeSloppy() {
  try { arguments.callee = 1; return "set:" + (typeof arguments.callee); }
  catch (e) { return "TypeError"; }
}
out("callee sloppy set", setCalleeSloppy());

// ------------------------------------------------------- arguments in arrows
function arrowArgs() {
  var f = () => arguments;
  return list(f());
}
out("arrow arguments lexical", arrowArgs(1, 2));

var objArgs = {
  m: function () { return list(arguments); },
};
out("method arguments", objArgs.m(3, 4));

// ------------------------------------------------------------ closure creation
function makeNamed() { return function inner(a, b) { return a + b + inner.length; }; }
var named = makeNamed();
out("named closure", named(1, 2) + "/" + named.name + "/" + named.length);
out("named closure proto", typeof named.prototype + "/" + (named.prototype.constructor === named));
var anon = (function () { return function (a) { return a; }; })();
out("anon closure name", "[" + anon.name + "]/" + anon.length);
var arrow = (function () { var f = (x) => x * 2; return f; })();
out("arrow closure", arrow(3) + "/" + arrow.name + "/" + (arrow.prototype === undefined));
function inLoop(n) {
  var sum = 0;
  for (var i = 0; i < n; i++) {
    var f = function (x) { return x + i; };
    sum += f(1) + f.name.length;
  }
  return sum;
}
out("closures in loop", inLoop(3));
function* genClosure() {
  yield 1;
  yield 2;
}
var g1 = genClosure;
out("generator fn", typeof g1.prototype + "/" + typeof g1.prototype.constructor + "/" + (g1.prototype.constructor === g1.constructor));
class Klass {
  method() { return "m"; }
  static smethod() { return "s"; }
}
out("class methods", Klass.prototype.method.name + "/" + Klass.smethod.name + "/" + (Klass.prototype.method.prototype === undefined));
var boundName = named.bind(null, 1);
out("bound closure", boundName.name + "/" + boundName.length);
out("closure attributes", (function () {
  var d = Object.getOwnPropertyDescriptor(named, "name");
  var l = Object.getOwnPropertyDescriptor(named, "length");
  return [d.writable, d.enumerable, d.configurable, l.writable, l.enumerable, l.configurable].join(",");
})());
out("closure own names", names(named));

// ---------------------------------------------------- this binding: every kind
function thisKind() {
  if (this === undefined) return "undefined";
  if (this === null) return "null";
  if (typeof this === "number") return "number:" + this;
  if (typeof this === "string") return "string:" + this;
  if (typeof this === "boolean") return "bool:" + this;
  return "object";
}
function strictThis() { "use strict"; return thisKind.call(this); }
out("this undefined", thisKind());
out("this null", thisKind.call(null));
out("this number", thisKind.call(5));
out("this string", thisKind.call("s"));
out("this bool", thisKind.call(true));
out("this object", thisKind.call({}));
out("strict this undefined", strictThis.call(undefined));
out("strict this null", strictThis.call(null));
out("strict this number", strictThis.call(7));
out("apply this", thisKind.apply(3, []));
out("bind this", thisKind.bind(4)());
out("method this", ({ m: thisKind }).m());
out("detached this", (function () { var m = ({ m: thisKind }).m; return m(); })());

// ---------------------------------------------------------------- spread/rest
function rest(a, ...r) { return a + "/" + r.length + "/" + list(r); }
out("rest", rest(1, 2, 3, 4));
out("spread", rest(...[7, 8, 9]));
out("spread empty", rest(...[]));
out("spread mixed", rest(1, ...[2, 3]));
function defs(a, b = 10, c = a + b) { return a + "/" + b + "/" + c + "/" + arguments.length; }
out("defaults", defs(1));
out("defaults 2", defs(1, 2, 3));
out("function length defaults", defs.length);
function destr({ a, b = 2 }, [c]) { return a + "/" + b + "/" + c; }
out("destructured", destr({ a: 1 }, [3]) + "/" + destr.length);

// ------------------------------------------------ throw through 3 frames + finally
function t3() { throw new Error("boom"); }
function t2() { t3(); }
function t1() { t2(); }
out("throw through frames", (function () {
  var log = [];
  try {
    try { t1(); } finally { log.push("inner-finally"); }
  } catch (e) {
    log.push("caught:" + e.message);
  }
  return log.join(",");
})());

// ------------------------------------------------------ generator resumed twice
function* counter() {
  var got = yield 1;
  var got2 = yield got + 1;
  return got2 + 10;
}
out("generator", (function () {
  var it = counter();
  var r = [];
  r.push(JSON.stringify(it.next()));
  r.push(JSON.stringify(it.next(5)));
  r.push(JSON.stringify(it.next(100)));
  r.push(JSON.stringify(it.next()));
  return r.join(" ");
})());

// ------------------------------------------------------------- async awaited
var asyncLog = [];
async function add(a, b) { return a + b; }
async function boom() { throw new Error("async-boom"); }
add(2, 3).then(function (v) { asyncLog.push("sum=" + v); });
boom().catch(function (e) { asyncLog.push("caught=" + e.message); });
print("async pending " + asyncLog.length);

// ------------------------------------------ constructor returning obj vs primitive
function CtorPrim(a) { this.a = a; return 5; }
function CtorObj(a) { this.a = a; return { b: a + 1 }; }
out("ctor primitive", new CtorPrim(1).a);
out("ctor object", new CtorObj(1).b + "/" + (new CtorObj(1).a === undefined));
out("ctor no new", (function () { try { CtorPrim(1); return "ok"; } catch (e) { return e.name; } })());

// ------------------------------------------------------------ super() in class
class Base {
  constructor(x) { this.x = x; }
  get() { return "base:" + this.x; }
}
class Derived extends Base {
  constructor(x) { super(x * 2); this.y = x; }
  get() { return super.get() + "/" + this.y; }
}
out("super derived", new Derived(3).get());

// ------------------------------------------------------- Proxy apply trap count
out("proxy apply", (function () {
  var count = 0;
  var p = new Proxy(function (a, b) { return a + b; }, {
    apply: function (t, th, args) { count++; return t.apply(th, args) + 100; },
  });
  var r1 = p(1, 2);
  var r2 = p.call(null, 3, 4);
  var r3 = Reflect.apply(p, undefined, [5, 6]);
  return r1 + "/" + r2 + "/" + r3 + "/count=" + count;
})());

// -------------------------------------- argument side effects: order and count
out("argument order", (function () {
  var log = [];
  function f(a, b, c) { return a + b + c + "/" + log.join(","); }
  var r = f((log.push("a"), 1), (log.push("b"), 2), (log.push("c"), 3));
  return r;
})());
out("argument throwing stops later args", (function () {
  var log = [];
  function f(a, b) { return a + b; }
  try {
    f((log.push("a"), 1), (log.push("b"), (function () { throw new Error("x"); })()));
  } catch (e) {
    log.push("caught");
  }
  return log.join(",");
})());
out("arguments object does not re-evaluate", (function () {
  var n = 0;
  function f(a) { return arguments.length + "/" + n; }
  return f((n++, 1));
})());

// ------------------------------------------------------------- eval in callee
function evalCallee() {
  var local = 5;
  eval("var local2 = local + 1;");
  return local + "/" + local2 + "/" + arguments.length;
}
out("eval in callee", evalCallee(1, 2));
function evalArguments() {
  eval("arguments[0] = 77");
  return arguments[0];
}
out("eval mutates arguments", evalArguments(1));

// ---------------------------------------------------- call/apply edge cases
out("apply null args", thisKind.apply(undefined, null) + "/" + thisKind.apply(undefined));
out("apply arraylike", function (a) { return a; }.apply(null, { length: 1, 0: "z" }));
out("call chain", Function.prototype.call.call(function (a) { return a; }, null, 9));
out("apply non-object args", (function () {
  try { thisKind.apply(null, 5); return "no-throw"; } catch (e) { return e.name; }
})());
out("bind length", (function (a, b) { return a; }).bind(null, 1).length);
out("bind name", (function (a) { return a; }).bind(null).name);
out("bound this kinds", [5, "s", true, null, undefined].map(function (v) {
  return function () { return thisKind.call(this); }.bind(v)();
}).join("|"));

// The async jobs above run before this one (FIFO), so their log is complete.
Promise.resolve().then(function () { print("async log " + asyncLog.join(",")); });

print("END");
