// Shape / property differential: JX vs node.
//
// Every line is `ok <name>` or `FAIL <name> got=<...> want=<...>`; the last
// line is `SUMMARY pass=<n> fail=<n>`. A correct engine prints `fail=0`, and
// the two engines' output must be BYTE-IDENTICAL (nothing here is timed).
//
// It exercises exactly what a hidden-class / own-slot change can break:
// property identity, slot offsets, enumeration order, and the descriptor
// machinery layered on top of them.
var out = (typeof print === "function") ? print : function (s) { console.log(String(s)); };
var pass = 0, fail = 0;
function show(v) {
  if (v === undefined) return "undefined";
  if (v === null) return "null";
  if (typeof v === "string") return JSON.stringify(v);
  if (typeof v === "object") return JSON.stringify(v);
  if (typeof v === "symbol") return "symbol";
  return String(v);
}
function eq(name, got, want) {
  if (got === want) { pass++; out("ok " + name); }
  else { fail++; out("FAIL " + name + " got=" + show(got) + " want=" + show(want)); }
}

// ---------------------------------------------------------------- N x M ----
// N objects, each receiving M own data properties, built one at a time.
(function () {
  var N = 12, M = 7;
  var objs = [];
  for (var i = 0; i < N; i++) {
    var o = {};
    for (var j = 0; j < M; j++) { o["k" + j] = i * 100 + j; }
    objs[i] = o;
  }
  eq("nm.keys.0", Object.keys(objs[0]).join(","), "k0,k1,k2,k3,k4,k5,k6");
  eq("nm.keys.last", Object.keys(objs[N - 1]).join(","), "k0,k1,k2,k3,k4,k5,k6");
  eq("nm.len", Object.keys(objs[5]).length, 7);
  var good = true;
  for (var i = 0; i < N; i++) {
    for (var j = 0; j < M; j++) {
      if (objs[i]["k" + j] !== i * 100 + j) good = false;
    }
  }
  eq("nm.values", good, true);
  eq("nm.slot0", objs[9].k0, 900);
  eq("nm.slot3", objs[9].k3, 903);
  eq("nm.slot6", objs[9].k6, 906);
  objs[3].k4 = -1;
  eq("nm.rewrite", objs[3].k4, -1);
  eq("nm.rewrite.neighbour", objs[3].k5, 305);
  eq("nm.rewrite.other", objs[2].k4, 204);
  // a fresh object with the same names re-uses the same shape family
  var same = { k0: 0, k1: 1, k2: 2, k3: 3, k4: 4, k5: 5, k6: 6 };
  eq("nm.literal.keys", Object.keys(same).join(","), Object.keys(objs[0]).join(","));
  eq("nm.literal.value", same.k5, 5);
  eq("nm.hasmany", Object.getOwnPropertyNames(objs[11]).length, 7);
  eq("nm.in.0", "k0" in objs[11], true);
  eq("nm.in.absent", "zz" in objs[11], false);
  eq("nm.delete", (delete objs[11].k2), true);
  eq("nm.delete.seen", objs[11].k2, undefined);
  eq("nm.delete.order", Object.keys(objs[11]).join(","), "k0,k1,k3,k4,k5,k6");
  eq("nm.delete.rest.ok", objs[11].k3, 1103);
})();

// ------------------------------------------------------- duplicate keys ----
(function () {
  var d = { a: 1, b: 2, a: 3 };
  eq("dup.keys", Object.keys(d).join(","), "a,b");
  eq("dup.last-wins", d.a, 3);
  var d2 = {};
  d2.x = 1; d2.y = 2; d2.x = 3;
  eq("dup.addorder.keys", Object.keys(d2).join(","), "x,y");
  eq("dup.addorder.value", d2.x, 3);
  var d3 = { p: 1, q: 2 };
  delete d3.p;
  d3.p = 9;
  eq("dup.readd.keys", Object.keys(d3).join(","), "q,p");
  eq("dup.readd.value", d3.p, 9);
})();

// ------------------------------------------------- string/integer keys ----
(function () {
  var ix = {};
  ix.b = 1; ix[2] = 2; ix[0] = 3; ix.a = 4; ix[1] = 5;
  eq("int.order", Object.keys(ix).join(","), "0,1,2,b,a");
  eq("int.v0", ix[0], 3);
  eq("int.v1", ix[1], 5);
  eq("int.v2", ix[2], 2);
  eq("int.vb", ix.b, 1);
  eq("int.va", ix.a, 4);
  eq("int.in.0", 0 in ix, true);
  eq("int.in.3", 3 in ix, false);
  eq("int.ownnames", Object.getOwnPropertyNames(ix).join(","), "0,1,2,b,a");
  ix["10"] = 10; ix["9"] = 9;
  eq("int.sparse.order", Object.keys(ix).join(","), "0,1,2,9,10,b,a");
  eq("int.sparse.v10", ix["10"], 10);
  // a long string key (past any inline buffer) must still resolve
  var lk = "a-very-long-property-name-well-past-any-inline-cache-buffer";
  ix[lk] = 7;
  eq("int.longkey", ix[lk], 7);
  eq("int.longkey.order", Object.keys(ix)[Object.keys(ix).length - 1], lk);
})();

// ------------------------------------------------------------- symbols ----
(function () {
  var s1 = Symbol("one"), s2 = Symbol("two");
  var o = {};
  o[s1] = 11;
  o[s2] = 22;
  o.plain = 3;
  eq("sym.read.1", o[s1], 11);
  eq("sym.read.2", o[s2], 22);
  eq("sym.keys", Object.keys(o).join(","), "plain");
  eq("sym.ownsymbols", Object.getOwnPropertySymbols(o).length, 2);
  eq("sym.plain", o.plain, 3);
  var key = Symbol.for("shared");
  var a = {}; a[key] = "x";
  eq("sym.for", a[Symbol.for("shared")], "x");
  eq("sym.absent", o[Symbol("one")], undefined);
  delete o[s1];
  eq("sym.deleted", o[s1], undefined);
  eq("sym.other-intact", o[s2], 22);
})();

// ------------------------------------------------- computed property names ----
(function () {
  var n = "zz";
  var o = { [n]: 7, ["y" + 1]: 8, ["a"]: 1 };
  eq("computed.keys", Object.keys(o).join(","), "zz,y1,a");
  eq("computed.zz", o.zz, 7);
  eq("computed.y1", o.y1, 8);
  eq("computed.a", o.a, 1);
  eq("computed.absent", o["y2"], undefined);
  var p = "p";
  var o2 = {};
  for (var i = 0; i < 5; i++) { o2["" + p + i] = i; }
  eq("computed.loop.keys", Object.keys(o2).join(","), "p0,p1,p2,p3,p4");
  eq("computed.loop.v3", o2.p3, 3);
  eq("computed.in", "p4" in o2, true);
  eq("computed.names", Object.getOwnPropertyNames(o2).join(","), "p0,p1,p2,p3,p4");
  o2[p0 = "p1"] = 99;
  eq("computed.rewrite", o2.p1, 99);
  eq("computed.rewrite.order", Object.keys(o2).join(","), "p0,p1,p2,p3,p4");
})();

// --------------------------------------------------- getter and setter ----
(function () {
  var o = {
    _v: 1,
    get v() { return this._v * 2; },
    set v(x) { this._v = x; }
  };
  eq("accessor.get", o.v, 2);
  o.v = 5;
  eq("accessor.set", o._v, 5);
  eq("accessor.get2", o.v, 10);
  eq("accessor.keys", Object.keys(o).join(","), "_v,v");
  var desc = Object.getOwnPropertyDescriptor(o, "v");
  eq("accessor.desc.get", typeof desc.get, "function");
  eq("accessor.desc.set", typeof desc.set, "function");
  eq("accessor.desc.enumerable", desc.enumerable, true);
  eq("accessor.plain.desc", Object.getOwnPropertyDescriptor(o, "_v").writable, true);
  o["w"] = 1;
  eq("accessor.after.keys", Object.keys(o).join(","), "_v,v,w");
  eq("accessor.after.v", o.v, 10);
  // a getter on an object with many own data properties
  var wide = {};
  for (var i = 0; i < 20; i++) { wide["f" + i] = i; }
  Object.defineProperty(wide, "sum", { get: function () {
    var t = 0;
    for (var i = 0; i < 20; i++) { t += this["f" + i]; }
    return t;
  }, enumerable: true, configurable: true });
  eq("accessor.wide.sum", wide.sum, 190);
  eq("accessor.wide.count", Object.keys(wide).length, 21);
  eq("accessor.wide.last", Object.keys(wide)[20], "sum");
})();

// ----------------------------------------------------- defineProperty ----
(function () {
  var o = {};
  Object.defineProperty(o, "h", {
    value: 42, enumerable: false, writable: true, configurable: true
  });
  eq("def.hidden.value", o.h, 42);
  eq("def.hidden.keys", Object.keys(o).length, 0);
  eq("def.hidden.names", Object.getOwnPropertyNames(o).join(","), "h");
  eq("def.hidden.desc.enumerable", Object.getOwnPropertyDescriptor(o, "h").enumerable, false);
  o.h = 43;
  eq("def.writable", o.h, 43);
  Object.defineProperty(o, "ro", { value: 1, enumerable: true, writable: false, configurable: true });
  o.ro = 2;
  eq("def.readonly", o.ro, 1);
  eq("def.readonly.keys", Object.keys(o).join(","), "ro");
  var order = {};
  Object.defineProperty(order, "first", { value: 1, enumerable: true });
  order.second = 2;
  order.third = 3;
  eq("def.order", Object.keys(order).join(","), "first,second,third");
  Object.defineProperty(order, "second", { get: function () { return 20; }, enumerable: true, configurable: true });
  eq("def.togetter", order.second, 20);
  eq("def.togetter.order", Object.keys(order).join(","), "first,second,third");
  var many = {};
  for (var i = 0; i < 30; i++) {
    Object.defineProperty(many, "d" + i, { value: i, enumerable: true, writable: true, configurable: true });
  }
  eq("def.many.count", Object.keys(many).length, 30);
  eq("def.many.order", Object.keys(many).slice(0, 3).join(","), "d0,d1,d2");
  eq("def.many.last", many.d29, 29);
  eq("def.many.v17", many.d17, 17);
})();

// ------------------------------------------------------ frozen / sealed ----
(function () {
  var f = { a: 1, b: 2 };
  Object.freeze(f);
  f.a = 9;
  f.c = 9;
  eq("frozen.value", f.a, 1);
  eq("frozen.no-add", f.c, undefined);
  eq("frozen.keys", Object.keys(f).join(","), "a,b");
  eq("frozen.is", Object.isFrozen(f), true);
  eq("frozen.sealed-too", Object.isSealed(f), true);
  eq("frozen.desc.writable", Object.getOwnPropertyDescriptor(f, "a").writable, false);
  var s = { a: 1, b: 2 };
  Object.seal(s);
  s.a = 2;
  delete s.b;
  s.c = 3;
  eq("sealed.write", s.a, 2);
  eq("sealed.no-delete", s.b, 2);
  eq("sealed.no-add", s.c, undefined);
  eq("sealed.is", Object.isSealed(s), true);
  eq("sealed.not-frozen", Object.isFrozen(s), false);
  var s2 = {};
  for (var i = 0; i < 15; i++) { s2["e" + i] = i; }
  Object.seal(s2);
  eq("sealed.wide.count", Object.keys(s2).length, 15);
  eq("sealed.wide.v14", s2.e14, 14);
})();

// ----------------------------------------------------- prototype chain ----
(function () {
  var proto = { p: 1, q: 2 };
  var ch = Object.create(proto);
  ch.c = 3;
  eq("proto.read.inherited", ch.p, 1);
  eq("proto.read.own", ch.c, 3);
  eq("proto.keys.own-only", Object.keys(ch).join(","), "c");
  eq("proto.names.own-only", Object.getOwnPropertyNames(ch).join(","), "c");
  var fi = [];
  for (var k in ch) { fi.push(k); }
  eq("proto.forin.sorted", fi.slice().sort().join(","), "c,p,q");
  eq("proto.in.inherited", "q" in ch, true);
  eq("proto.hasown.inherited", Object.prototype.hasOwnProperty.call(ch, "q"), false);
  proto.p = 10;
  eq("proto.mutation.seen", ch.p, 10);
  ch.q = 20;
  eq("proto.own-shadows", ch.q, 20);
  eq("proto.keys.after-shadow", Object.keys(ch).join(","), "c,q");
  eq("proto.own-names.after", Object.getOwnPropertyNames(ch).join(","), "c,q");
  var deep = Object.create(Object.create(Object.create({ z: 26 })));
  eq("proto.deep", deep.z, 26);
  deep.y = 25;
  eq("proto.deep.own", Object.keys(deep).join(","), "y");
})();

// -------------------------------------- shared shape via Object.assign ----
(function () {
  var tmpl = {};
  for (var i = 0; i < 24; i++) { tmpl["m" + i] = i; }
  var copies = [];
  for (var n = 0; n < 40; n++) { copies[n] = Object.assign({}, tmpl); }
  eq("assign.count", copies.length, 40);
  eq("assign.keys", Object.keys(copies[0]).join(","), Object.keys(tmpl).join(","));
  eq("assign.keys.last", Object.keys(copies[39]).join(","), Object.keys(tmpl).join(","));
  var good = true;
  for (var n = 0; n < 40; n++) {
    for (var i = 0; i < 24; i++) { if (copies[n]["m" + i] !== i) good = false; }
  }
  eq("assign.values", good, true);
  copies[7].m3 = -3;
  eq("assign.independent", copies[7].m3, -3);
  eq("assign.source-intact", copies[8].m3, 3);
  eq("assign.tmpl-intact", tmpl.m3, 3);
  eq("assign.len", Object.keys(copies[0]).length, 24);
  eq("assign.slot0", copies[39].m0, 0);
  eq("assign.slot23", copies[39].m23, 23);
  eq("assign.names", Object.getOwnPropertyNames(copies[1]).length, 24);
})();

// --------------------------------------------- Map / Set object keys ----
(function () {
  var m = new Map();
  var k1 = { id: 1 }, k2 = { id: 2 }, k3 = { id: 1 };
  m.set(k1, "a");
  m.set(k2, "b");
  m.set(k1, "c");
  eq("map.size", m.size, 2);
  eq("map.get.k1", m.get(k1), "c");
  eq("map.get.k2", m.get(k2), "b");
  eq("map.has.k1", m.has(k1), true);
  eq("map.has.structural-equal-object", m.has(k3), false);
  m.set(k3, "d");
  eq("map.size.structural-adds", m.size, 3);
  m.delete(k2);
  eq("map.size.after-delete", m.size, 2);
  eq("map.has.deleted", m.has(k2), false);
  var st = new Set();
  st.add(k1); st.add(k1); st.add(k2);
  eq("set.size", st.size, 2);
  eq("set.has", st.has(k1), true);
  eq("set.has.equal", st.has(k3), false);
  st.delete(k1);
  eq("set.size.after-delete", st.size, 1);
  // the object keys keep their own property shapes
  eq("map.key.shape", Object.keys(k1).join(","), "id");
  eq("map.key.value", k1.id, 1);
  // a Map keyed by many freshly built objects
  var big = new Map();
  for (var i = 0; i < 64; i++) { var k = {}; k["a" + i] = i; k.tag = i; big.set(k, i); }
  eq("map.big.size", big.size, 64);
  var total = 0;
  big.forEach(function (v, k) { total += v + k.tag; });
  eq("map.big.total", total, 2 * (63 * 64 / 2));
  var setBig = new Set();
  for (var i = 0; i < 64; i++) { setBig.add({ n: i }); }
  eq("set.big.size", setBig.size, 64);
})();

// ------------------------------------------- enumeration after mutation ----
(function () {
  var o = {};
  for (var i = 0; i < 10; i++) { o["z" + i] = i; }
  delete o.z3;
  delete o.z7;
  eq("enum.after-delete", Object.keys(o).join(","), "z0,z1,z2,z4,z5,z6,z8,z9");
  o.z3 = 33;
  o.z7 = 77;
  eq("enum.after-readd", Object.keys(o).join(","), "z0,z1,z2,z4,z5,z6,z8,z9,z3,z7");
  eq("enum.value", o.z3, 33);
  eq("enum.entries.len", Object.entries(o).length, 10);
  eq("enum.entries.first", Object.entries(o)[0].join(":"), "z0:0");
  eq("enum.values.join", Object.values(o).join(","), "0,1,2,4,5,6,8,9,33,77");
  eq("enum.json", JSON.stringify(o), '{"z0":0,"z1":1,"z2":2,"z4":4,"z5":5,"z6":6,"z8":8,"z9":9,"z3":33,"z7":77}');
  var wide = {};
  for (var i = 0; i < 40; i++) { wide["w" + i] = i; }
  delete wide.w0;
  delete wide.w39;
  eq("enum.wide.count", Object.keys(wide).length, 38);
  eq("enum.wide.first", Object.keys(wide)[0], "w1");
  eq("enum.wide.last", Object.keys(wide)[37], "w38");
  eq("enum.wide.slot", wide.w20, 20);
})();

out("SUMMARY pass=" + pass + " fail=" + fail);
