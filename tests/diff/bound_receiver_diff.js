// Bound-method / bound-receiver differential across compacting collections —
// engine-neutral, self-checking.
//
// Every assertion prints one `ok <n> <tag>` or `FAIL <n> <tag> got=<...>
// want=<...>` line and nothing else. The script owns its expected values, so
// it is a differential without needing a second engine on the machine: run it
// on node (the oracle) and on both jx tiers and compare the outputs byte for
// byte, or just count the `FAIL` lines.
//
// ## What this file is for
//
// A `Value` that carries a heap reference inside another variant — today
// `BuiltinMethod { receiver: Box<Value::Object(..)> }`, the value a property
// read produces for a builtin method (`o.hasOwnProperty`, `arr.push`,
// `o.toString`) — must be pinned *and* followed across a moving collection
// exactly like a bare `Value::Object`. A walker that only pins object slots
// leaves the receiver collectible (use-after-free) and, when the heap
// compacts, holding a stale index (a wrong answer, not a decline).
//
// So every assertion here is written as "create the reference, force enough
// churn to collect and compact, then use it":
//
//   * a bound function (`bind`) whose `this` is an object;
//   * a method extracted and called later through `call`;
//   * an object holding a bound method of *another* object;
//   * a bound method in an array, in a `Map`, and inside a closure;
//   * a getter that returns a fresh bound method;
//   * `bind` chains, including a chain built after the churn;
//   * a receiver that is reachable **only** through the bound method;
//   * builtin-method values, whose receiver lives inside the `Value` itself:
//     `hasOwnProperty`, `toString`, `valueOf`, `push`, `join`, `slice`,
//     `map` (a receiver-carrying callable passed as an argument);
//   * `this` identity (`===`) and a field read through `this`, so a receiver
//     that was collected, relocated onto another object, or replaced by a
//     different live object is observable.
//
// `churn` allocates plain objects and drops them: past ~256 live-then-dead
// objects the collector compacts (JX-GC: `compacted=1`), which is the
// relocation this file exists to survive.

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

// How much garbage one `churn` call produces. The collector's first budget is
// 4 096 objects and it compacts once ≥256 objects are at least half dead, so
// ~1 500 per call collects within two calls and relocates repeatedly over the
// file. (Measured on the pre-fix binary: churn 0 / 300 clean, 1 000 / 3 000 /
// 6 000 all reproduced the stale-receiver wrong answer.)
var CHURN = 1500;

// Allocate and drop plain objects. Returns a number derived from them so no
// engine can elide the loop; the objects themselves are garbage by the time
// the next statement runs.
function churn(k) {
  var acc = 0;
  for (var i = 0; i < k; i = i + 1) {
    var o = { a: i, b: i + 1, c: "s" + i };
    acc = acc + o.a + o.b;
  }
  return acc;
}

// ---------------------------------------------------------------------------
// 1. bind / extracted method / call — `this` is the object, across churn
// ---------------------------------------------------------------------------

var o = { n: 7, m: function () { return this.n; } };
var bound = o.m.bind(o);
var extracted = o.m;
churn(CHURN);
eq("bind-this", bound(), 7);
eq("extract-call-this", extracted.call(o), 7);
eq("bind-this-after-field-write", (function () { o.n = 9; churn(CHURN); return bound(); })(), 9);
eq("extract-call-after-field-write", (function () { o.n = 11; churn(CHURN); return extracted.call(o); })(), 11);

// The receiver is reachable ONLY through the bound method.
var lonely = (function () {
  var only = { n: 5, m: function () { return this.n; } };
  return only.m.bind(only);
})();
churn(CHURN);
eq("receiver-only-in-bound-method", lonely(), 5);

// ---------------------------------------------------------------------------
// 2. an object holding a bound method of another object
// ---------------------------------------------------------------------------

var other = { n: 42, m: function () { return this.n; } };
var holder = { h: other.m.bind(other), plain: 1 };
churn(CHURN);
eq("object-holds-bound-method", holder.h(), 42);
eq("object-holds-bound-method-identity", holder.h() === 42, true);
other.n = 43;
churn(CHURN);
eq("object-holds-bound-method-after-write", holder.h(), 43);

// ---------------------------------------------------------------------------
// 3. a bound method in an array, in a Map, inside a closure
// ---------------------------------------------------------------------------

var arr = [bound, extracted.bind(o), other.m.bind(other)];
churn(CHURN);
eq("array-holds-bound-method", arr[0](), 11);
eq("array-holds-bound-method-2", arr[1](), 11);
eq("array-holds-bound-method-3", arr[2](), 43);

var map = new Map();
map.set("k", bound);
map.set("j", other.m.bind(other));
churn(CHURN);
eq("map-holds-bound-method", map.get("k")(), 11);
eq("map-holds-bound-method-2", map.get("j")(), 43);

function wrap(f) { return function () { return f(); }; }
var wrapped = wrap(bound);
churn(CHURN);
eq("closure-holds-bound-method", wrapped(), 11);

// ---------------------------------------------------------------------------
// 4. a getter that returns a fresh bound method
// ---------------------------------------------------------------------------

var withGetter = {
  n: 13,
  m: function () { return this.n; },
  get b() { return this.m.bind(this); }
};
var fromGetter = withGetter.b;
churn(CHURN);
eq("getter-returns-bound-method", fromGetter(), 13);
eq("getter-returns-fresh-each-time", withGetter.b !== withGetter.b, true);
eq("getter-bound-method-after-write", (function () {
  withGetter.n = 14;
  churn(CHURN);
  return fromGetter();
})(), 14);

// ---------------------------------------------------------------------------
// 5. bind chains
// ---------------------------------------------------------------------------

var chain = bound.bind(null).bind(null).bind(null);
churn(CHURN);
eq("bind-chain", chain(), 11);
var builtAfterChurn = (function () {
  churn(CHURN);
  return o.m.bind(o).bind(null);
})();
churn(CHURN);
eq("bind-chain-built-after-churn", builtAfterChurn(), 11);

// ---------------------------------------------------------------------------
// 6. builtin-method values: the receiver lives inside the Value itself
// ---------------------------------------------------------------------------

var host = { n: 7, tag: "host" };
var hasOwn = host.hasOwnProperty;
var toString = host.toString;
var valueOf = host.valueOf;
churn(CHURN);
eq("builtin-hasOwnProperty", hasOwn.call(host, "n"), true);
eq("builtin-hasOwnProperty-missing", hasOwn.call(host, "zzz"), false);
eq("builtin-toString-type", typeof toString.call(host), "string");
eq("builtin-toString-value", toString.call(host), "[object Object]");
eq("builtin-valueOf-identity", valueOf.call(host) === host, true);

var nums = [1, 2, 3];
var push = nums.push;
var join = nums.join;
var slice = nums.slice;
churn(CHURN);
eq("builtin-push-returns-length", push.call(nums, 4), 4);
eq("builtin-push-mutated-receiver", nums.length, 4);
eq("builtin-join", join.call(nums), "1,2,3,4");
eq("builtin-slice", slice.call(nums, 1, 3).length, 2);
eq("builtin-slice-contents", slice.call(nums, 1, 3).join("-"), "2-3");

// A receiver-carrying callable passed as an argument and used after churn.
function applyTo(f, receiver, arg) { churn(CHURN); return f.call(receiver, arg); }
eq("receiver-carrying-arg", applyTo(hasOwn, host, "tag"), true);
eq("receiver-carrying-arg-2", applyTo(join, nums), "1,2,3,4");

// A bound method stored as a property of an object that is itself collected.
var transient = { holder: { h: host.hasOwnProperty }, gone: null };
churn(CHURN);
eq("builtin-in-object-field", transient.holder.h.call(host, "tag"), true);
transient = null;
churn(CHURN);
eq("builtin-after-holder-dropped", hasOwn.call(host, "n"), true);

// ---------------------------------------------------------------------------
// 7. the resolving cell: a receiver reachable only through the bound method
// ---------------------------------------------------------------------------

// `Promise.withResolvers()` hands out `resolve`/`reject` as builtin-method
// values whose receiver is the promise's internal cell, and
// `PromiseInternal.resolve` consumes that stored receiver (it is not a
// "uses the call's this" method). So this is the one shape where a receiver
// that was collected, or relocated without being followed, is *observable*:
// the engine raises `invalid Promise resolving cell` instead of settling.
//
// The capability object is kept alive through its promise, so the cell must be
// *followed* (a missed remap), and `settleOnly` holds the function and nothing
// else, so the cell must be *pinned* (a missed pin).
function settleHeld(kind) {
  var cap = Promise.withResolvers();
  var f = kind === "resolve" ? cap.resolve : cap.reject;
  churn(CHURN);
  var err = "none";
  try {
    if (kind === "resolve") { f(42); } else { f(new Error("expected")); }
  } catch (e) {
    err = String(e);
  }
  // Observe the promise so neither engine aborts on an unhandled rejection.
  cap.promise.catch(function () {});
  return err;
}
eq("resolve-held-across-compaction", settleHeld("resolve"), "none");
eq("reject-held-across-compaction", settleHeld("reject"), "none");

function settleOnly(kind) {
  var cap = Promise.withResolvers();
  var f = kind === "resolve" ? cap.resolve : cap.reject;
  cap = null;                       // the cell is reachable only through `f`
  churn(CHURN);
  var err = "none";
  try {
    if (kind === "resolve") { f(42); } else { f(new Error("expected")); }
  } catch (e) {
    err = String(e);
  }
  return err;
}
// Only the resolve arm: a rejection whose promise nobody observes is an
// unhandled rejection, which node treats as a fatal error at exit, so it could
// not be compared across engines. The reject path is covered above, where the
// capability's promise is kept and observed.
eq("resolving-cell-only-in-bound-method", settleOnly("resolve"), "none");

// An executor's `resolve` parameter is the same value, held in a register of
// a frame that outlives the churn.
var executorErr = "unset";
new Promise(function (resolve) {
  var r = resolve;
  churn(CHURN);
  try { r(7); executorErr = "none"; } catch (e) { executorErr = String(e); }
});
eq("executor-resolve-held", executorErr, "none");

// ---------------------------------------------------------------------------
// 8. repeated extraction + churn (the relocation loop)
// ---------------------------------------------------------------------------

for (var i = 0; i < 20; i = i + 1) {
  var recv = { n: i, m: function () { return this.n; } };
  var f = recv.m.bind(recv);
  var e = recv.m;
  churn(CHURN);
  eq("loop-" + i + "-bind", f(), i);
  eq("loop-" + i + "-extract", e.call(recv), i);
}

// ---------------------------------------------------------------------------
// 9. this-identity across a churn that follows the call chain
// ---------------------------------------------------------------------------

var deep = { n: 1, m: function (k) { return k === 0 ? this.n : this.m(k - 1); } };
var deepBound = deep.m.bind(deep);
churn(CHURN);
eq("recursive-this", deepBound(5), 1);

var identity = { m: function () { return this; } };
var idBound = identity.m.bind(identity);
churn(CHURN);
eq("this-identity", idBound() === identity, true);
eq("this-identity-not-a-copy", idBound().m === identity.m, true);

out("assertions=" + n + " fails=" + fails);
