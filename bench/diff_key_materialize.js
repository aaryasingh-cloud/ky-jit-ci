if (typeof print === "undefined") { var print = console.log; }
// Differential: array element/property semantics around the const-pool key
// jx (vm-only and default tier) and node v22.24.0 must print identical text.
// 96 lines of cases; no engine-specific formatting.
function p(label, v) { print(label + "=" + String(v)); }
if (typeof print === "undefined") { var print = console.log; }
function tryit(label, f) {
  try { p(label, f()); } catch (e) { p(label, e.constructor.name); }
}

// ---- push / pop / shift / unshift / splice / concat / fill / copyWithin ----
var a = [1, 2, 3];
p("push.ret", a.push(4, 5));
p("push.arr", a.join(","));
p("pop.ret", a.pop());
p("pop.arr", a.join(","));
p("shift.ret", a.shift());
p("shift.arr", a.join(","));
p("unshift.ret", a.unshift(0, 9));
p("unshift.arr", a.join(","));
p("splice.ret", a.splice(1, 2, "x").join(","));
p("splice.arr", a.join(","));
p("concat.arr", [1].concat([2, 3], 4).join(","));
p("fill.arr", [1, 2, 3, 4].fill(0, 1, 3).join(","));
p("copyWithin.arr", [1, 2, 3, 4, 5].copyWithin(0, 3).join(","));
p("length.after", a.length);

// ---- holes -----------------------------------------------------------------
var h = new Array(5);
p("hole.len", h.length);
p("hole.read0", String(h[0]));
p("hole.in1", 1 in h);
h[2] = "c";
p("hole.in2", 2 in h);
p("hole.join", h.join("|"));
p("hole.keys", Object.keys(h).join(","));
var d = [1, 2, 3];
delete d[1];
p("del.len", d.length);
p("del.read1", String(d[1]));
p("del.in1", 1 in d);
p("del.join", d.join("-"));

// ---- element-kind transitions (int -> double -> object -> string) -----------
var k = [1, 2, 3];
p("kind.int", k[0]);
k[0] = 1.5;
p("kind.dbl", k[0]);
k[0] = { tag: "o" };
p("kind.obj", k[0].tag);
k[0] = "s";
p("kind.str", k[0]);
p("kind.len", k.length);
var k2 = [];
k2[0] = 0.25;
p("kind.grow", k2.join(","));

// ---- length truncation / extension ----------------------------------------
var t = [1, 2, 3, 4, 5];
t.length = 2;
p("trunc.arr", t.join(","));
p("trunc.len", t.length);
p("trunc.read4", String(t[4]));
t.length = 4;
p("ext.arr", t.join(","));
p("ext.in3", 3 in t);
p("ext.read3", String(t[3]));

// ---- sparse huge index ----------------------------------------------------
var sp = [];
sp[1000000] = 1;
p("sparse.len", sp.length);
p("sparse.read", sp[1000000]);
p("sparse.hole", String(sp[999999]));

// ---- non-canonical string keys --------------------------------------------
var nk = [10, 11, 12];
p("nc.01", String(nk["01"]));
p("nc.-1", String(nk["-1"]));
p("nc.1.0", String(nk["1.0"]));
p("nc.space1", String(nk[" 1"]));
nk["01"] = "zz";
p("nc.set.01", nk["01"]);
p("nc.len", nk.length);
p("nc.own", Object.keys(nk).join(","));

// ---- Array.prototype pollution --------------------------------------------
Array.prototype.extra = "E";
var pl = [1, 2];
p("poll.read", pl.extra);
p("poll.own", Object.prototype.hasOwnProperty.call(pl, "extra"));
Array.prototype[1] = "proto1";
var ph = new Array(3);
p("poll.hole", ph[1]);
delete Array.prototype[1];
delete Array.prototype.extra;
p("poll.clean", String(new Array(3)[1]));

// ---- frozen / sealed ------------------------------------------------------
var fz = Object.freeze([1, 2, 3]);
tryit("frozen.push", function () { return fz.push(4); });
p("frozen.len", fz.length);
p("frozen.read", fz[0]);
var sl = Object.seal([1, 2, 3]);
p("sealed.write", (sl[0] = 7, sl[0]));
tryit("sealed.push", function () { return sl.push(4); });
p("sealed.len", sl.length);

// ---- Proxy arrays (trap counts) -------------------------------------------
var gets = 0, sets = 0, has = 0;
var px = new Proxy([1, 2, 3], {
  get: function (t, k, r) { if (typeof k === "string" && k !== "length") gets++; return Reflect.get(t, k, r); },
  set: function (t, k, v, r) { sets++; return Reflect.set(t, k, v, r); },
  has: function (t, k) { has++; return Reflect.has(t, k); }
});
p("proxy.read", px[0] + px[1]);
px[2] = 9;
p("proxy.written", px[2]);
p("proxy.gets", gets > 0);
p("proxy.sets", sets);
p("proxy.has", ("2" in px) && has > 0);
p("proxy.len", px.length);

// ---- typed arrays ---------------------------------------------------------
var ta = new Int32Array(4);
ta[0] = 7;
ta[3] = -1;
p("ta.read", ta[0] + "," + ta[3]);
p("ta.oob", String(ta[4]));
p("ta.len", ta.length);
p("ta.nan", (ta[0] = 1.9, ta[0]));
var fa = new Float64Array(2);
fa[1] = 0.5;
p("ta.f64", fa[1]);
p("ta.map", Array.prototype.join.call(ta, "/"));

// ---- arguments ------------------------------------------------------------
function args1(x, y) {
  p("args.len", arguments.length);
  p("args.r0", arguments[0]);
  arguments[1] = "chg";
  p("args.w1", arguments[1]);
  p("args.in2", 2 in arguments);
  return arguments.length;
}
p("args.ret", args1(1, 2));

// ---- getter on Array.prototype[0] ----------------------------------------
var getterHits = 0;
Object.defineProperty(Array.prototype, "0", {
  configurable: true,
  get: function () { getterHits++; return "G"; },
  set: function (v) { getterHits += 100; }
});
var gh = new Array(2);
p("proto.get0", gh[0]);
p("proto.hits", getterHits);
delete Array.prototype[0];
p("proto.after", String(new Array(2)[0]));
p("done", "ok");
