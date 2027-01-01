// Call-machinery differential: every call shape the fast paths can touch.
// Runs unchanged on node v22.24.0 and on jx (both tiers); output must match.
if (typeof print === "undefined") { var print = console.log; }

var out = [];
function p() { out.push(Array.prototype.join.call(arguments, " ")); }

// ---- 0..5-arg calls, extra args, missing args -------------------------
function f0() { return arguments.length + ":" + (arguments[0] === undefined); }
function f1(a) { return a + "/" + arguments.length; }
function f2(a, b) { return a + "+" + b + "/" + arguments.length; }
function f3(a, b, c) { return a + b + c + "/" + arguments.length; }
function f4(a, b, c, d) { return a + b + c + d; }
function f5(a, b, c, d, e) { return a + b + c + d + e; }
p("f0()", f0());
p("f0(1,2,3)", f0(1, 2, 3));
p("f1()", f1());
p("f1(9)", f1(9));
p("f1(9,8)", f1(9, 8));
p("f2(1,2)", f2(1, 2));
p("f2(1)", f2(1));
p("f2()", f2());
p("f2(1,2,3)", f2(1, 2, 3));
p("f3(1,2)", f3(1, 2));
p("f3(1,2,3)", f3(1, 2, 3));
p("f4(1,2,3)", f4(1, 2, 3));
p("f5(1,2,3,4)", f5(1, 2, 3, 4));
p("f5(1,2,3,4,5,6)", f5(1, 2, 3, 4, 5, 6));

// ---- arguments object: length/index/aliasing, sloppy vs strict --------
function sloppyArg(a, b) { arguments[0] = 100; return a + "," + arguments[0] + "," + b + "," + arguments.length; }
function sloppyArg2(a, b) { a = 7; return a + "," + arguments[0] + "," + arguments[1]; }
function strictArg(a, b) { "use strict"; arguments[0] = 100; return a + "," + arguments[0] + "," + b + "," + arguments.length; }
function strictArg2(a, b) { "use strict"; a = 7; return a + "," + arguments[0] + "," + arguments[1]; }
p("sloppyArg", sloppyArg(1, 2));
p("sloppyArg2", sloppyArg2(1, 2));
p("strictArg", strictArg(1, 2));
p("strictArg2", strictArg2(1, 2));
function argIdent(a) { return arguments[0] === a; }
p("argIdent", argIdent(5));
function argNotArray(a) { return Array.isArray(arguments) + " " + Object.prototype.toString.call(arguments); }
p("argNotArray", argNotArray(1));
function argLen() { return arguments.length; }
p("argLen", argLen(1, 2, 3, 4));

// ---- this binding ----------------------------------------------------
var obj = { v: 42, m: function () { return this === obj ? "obj" : String(this.v); },
            m2: function (x) { return this.v + x; } };
p("method this", obj.m());
var detached = obj.m;
p("detached this", typeof detached());
p("call this", obj.m.call(obj));
p("call other this", obj.m2.call({ v: 5 }, 3));
p("apply this", obj.m2.apply({ v: 6 }, [4]));
var bound = obj.m2.bind({ v: 7 }, 1);
p("bind this", bound());
p("bind length/name", bound.length + "/" + bound.name);
var arrowHost = { v: 8, mk: function () { return () => this.v; } };
p("arrow this", arrowHost.mk()());
function Ctor(a) { this.a = a; }
var inst = new Ctor(3);
p("new this", inst.a + " " + (inst instanceof Ctor) + " " + Object.getPrototypeOf(inst).constructor.name);
function CtorRet() { this.x = 1; return { y: 2 }; }
p("new return obj", JSON.stringify(new CtorRet()));
function CtorPrim() { this.x = 1; return 5; }
p("new return prim", JSON.stringify(new CtorPrim()));
p("call null sloppy this", (function () { return this === undefined ? "undef" : (typeof this); }).call(null));

// ---- default + rest + destructured params ----------------------------
function defs(a, b, c) { b = b === undefined ? 20 : b; c = c === undefined ? 30 : c; return a + b + c; }
p("defaults", defs(1) + " " + defs(1, 2) + " " + defs(1, 2, 3));
function rest(a, ...r) { return a + "|" + r.length + "|" + r.join(","); }
p("rest", rest(1) + " " + rest(1, 2, 3));
function destr(a, { b, c }) { return a + b + c; }
p("destructured", destr(1, { b: 2, c: 3 }));
function destrArr([a, b], c) { return a + b + c; }
p("destructured array", destrArr([1, 2], 3));
p("defs length", defs.length + " " + rest.length + " " + destr.length);

// ---- spread calls ----------------------------------------------------
function sum3(a, b, c) { return a + b + c; }
var arr3 = [1, 2, 3];
p("spread", sum3(...arr3));
p("spread mixed", sum3(1, ...[2, 3]));
p("spread empty", sum3(...[]) + " " + sum3(...[], 1, 2));
function restCount(...r) { return r.length; }
p("spread into rest", restCount(...[1, 2, 3, 4, 5]));

// ---- recursion depth 50 ---------------------------------------------
function rec(n) { return n <= 0 ? 0 : n + rec(n - 1); }
p("rec50", rec(50));

// ---- a callee that throws through 3 frames --------------------------
function t3() { throw new Error("boom"); }
function t2() { t3(); }
function t1() { t2(); }
try { t1(); } catch (e) { p("throw through 3", e.message); }
function t2c() { try { t3(); } catch (e) { return "caught " + e.message; } }
p("throw caught inner", t1 === undefined ? "" : (function () { try { t2c(); return "ok"; } catch (e) { return "no"; } })());
function tc() { try { t3(); } finally { p("finally ran"); } }
try { tc(); } catch (e) { p("rethrow outer", e.message); }

// ---- generator called and resumed ------------------------------------
function* gen(n) { yield n; yield n + 1; return n + 2; }
var g = gen(10);
p("gen 1", JSON.stringify(g.next()));
p("gen 2", JSON.stringify(g.next()));
p("gen 3", JSON.stringify(g.next()));
p("gen done", JSON.stringify(g.next()));
function* genArg(a, b) { var x = yield a; yield x + b; }
var g2 = genArg(1, 2);
p("gen arg 1", JSON.stringify(g2.next()));
p("gen arg 2", JSON.stringify(g2.next(10)));

// ---- async function --------------------------------------------------
var asyncOut = [];
async function af(a) { var v = await Promise.resolve(a + 1); return v * 2; }
af(3).then(function (v) { asyncOut.push("af=" + v); });
p("af is function", typeof af + " " + af.length);
async function afThrow() { throw new Error("async boom"); }
afThrow().catch(function (e) { asyncOut.push("afThrow=" + e.message); });

// ---- Function.prototype.length / name --------------------------------
function namedFn(a, b, c) { }
p("named length/name", namedFn.length + "/" + namedFn.name);
var anon = function (a, b) { };
p("anon length/name", anon.length + "/" + JSON.stringify(anon.name));
var meth = { mm: function (a) { } }.mm;
p("method length/name", meth.length + "/" + meth.name);
p("builtin length/name", Math.max.length + "/" + Math.max.name + " " + Array.prototype.push.length + "/" + Array.prototype.push.name);

// ---- argument evaluation order and count -----------------------------
var log = [];
function side(tag, v) { log.push(tag); return v; }
function three(a, b, c) { return a + b + c; }
p("side effects value", three(side("a", 1), side("b", 2), side("c", 3)));
p("side effects order", log.join(""));
log.length = 0;
function zero() { log.push("callee"); return function (a, b) { log.push("body"); return a + b; }; }
p("callee eval once", zero()(side("x", 1), side("y", 2)) + " " + log.join(""));
log.length = 0;
var th = function () { log.push("callee evaluated"); return function (a) { return a; }; };
p("callee first", th()(side("arg", 9)) + " " + log.join(""));
// an argument expression that throws stops the later ones
var cnt = 0;
function icount() { cnt++; return cnt; }
function thrower() { throw new Error("arg boom"); }
try { three(icount(), thrower(), icount()); } catch (e) { p("arg throw order", cnt + " " + e.message); }

// ---- eval in a callee -------------------------------------------------
function withEval(a) { var local = a * 2; return eval("local + a"); }
p("eval in callee", withEval(4));
function evalDecl() { eval("var inner = 5;"); return typeof inner; }
p("eval decl in callee", evalDecl());

// ---- Proxy apply trap, counted ---------------------------------------
var applyCount = 0;
var target = function (a, b) { return a + b; };
var prox = new Proxy(target, {
  apply: function (t, thisArg, args) { applyCount++; return t.apply(thisArg, args) + 100; }
});
p("proxy apply", prox(1, 2) + " " + applyCount);
p("proxy apply 2", prox.call(null, 3, 4) + " " + applyCount);
p("proxy apply fn", Reflect.apply(prox, null, [5, 6]) + " " + applyCount);
p("proxy length/name", prox.length + "/" + prox.name);

// ---- Function.prototype.call / apply edges ---------------------------
function cp(a, b) { return this.tag + ":" + a + "," + b; }
p("call 0 args", cp.call({ tag: "t" }));
p("call extra", cp.call({ tag: "t" }, 1, 2, 3));
p("apply null", cp.apply({ tag: "u" }, null));
p("apply undefined", cp.apply({ tag: "u" }, undefined));
p("apply array-like rejected", (function () { try { cp.apply({ tag: "u" }, 5); return "no throw"; } catch (e) { return "TypeError"; } })());
p("reflect apply", Reflect.apply(cp, { tag: "v" }, [7, 8]));
p("call on non-function", (function () { try { Function.prototype.call.call(5); return "no throw"; } catch (e) { return e.constructor.name; } })());

// ---- strict callee keeps this exactly --------------------------------
function strictThis() { "use strict"; return this; }
p("strict this undefined", strictThis() === undefined);
p("strict this prim", strictThis.call(5));

// ---- flush (async results are appended in microtasks) ----------------
// Five microtask hops so the `await` continuations of BOTH async functions
// have run in every engine before the flush prints; the results are sorted so
// the two engines' scheduling order cannot show up as a difference.
var hops = Promise.resolve();
for (var h = 0; h < 5; h++) { hops = hops.then(function () { }); }
hops.then(function () {
  p("async results " + asyncOut.sort().join(" "));
  for (var i = 0; i < out.length; i++) print(out[i]);
});
