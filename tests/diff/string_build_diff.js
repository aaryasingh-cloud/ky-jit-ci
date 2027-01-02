// Incremental string building — engine-neutral, self-checking differential.
//
// Every assertion prints one `ok <n> <tag>` or
// `FAIL <n> <tag> got=<...> want=<...>` line and nothing else except a final
// `summary ok=<n> fail=<n>`. The script owns its expected values, so it is a
// differential without needing a second engine on the machine: run it under
// node (the oracle) and under both jx tiers and compare the outputs byte for
// byte — `diff <(node f) <(jx --tier=vm-only f)` — or just count `FAIL` lines.
//
// ## What this file is for
//
// A string accumulator (`s += "ab"`, `s += i`, `s = s + x + y`) is the single
// most common string-building shape in real programs. Two things must hold and
// are asserted here for every accumulator form:
//
//   1. **It runs at all** — the native tier's string arena used to refuse the
//      program outright past ~8 191 appends of two characters (`string arena
//      exhausted`), a refusal node answers in a millisecond. The 1 000 000
//      character builds below are the assertion that it no longer refuses.
//   2. **It is exact** — text, UTF-16 code-unit length, indexing, comparison,
//      `charCodeAt` across astral pairs, and string keys used in `Map`/`Set`
//      must all match node character for character. A string that silently
//      loses or reorders characters would be worse than the refusal it
//      replaced.
//
// Reading a lazy (rope) concatenation must be indistinguishable from reading a
// flat string, so every group finishes by *reading* what it built: `length`,
// `charAt`/`charCodeAt`/`[i]`, `slice`, `indexOf`, `===`, `<`, `split`,
// `toUpperCase`, `replace`, `repeat`, `padStart` and a `Map`/`Set` round trip.
//
// The groups, in order: (1) two-character appends, (2) one-character appends,
// (3) numeric appends, (4) boolean/nullish appends, (5) appends inside a
// function, (6) accumulator built then sliced/indexed/compared, (7) astral
// text built by concatenation, (8) the 1 000 000-character builds, (9)
// `repeat`/`padStart`/`padEnd`, (10) a concatenated key in `Map`/`Set` after
// heap churn, (11) `s += s` doubling, (12) number formatting into a built
// string, (13) `Array.prototype.join` building, (14) identity/interning, (15)
// equal strings from different paths.

var OUT = (typeof print === "function")
  ? print
  : function (s) { console.log(s); };

var __n = 0, __ok = 0, __fail = 0;

function show(v) {
  if (typeof v === "string") {
    if (v.length > 40) return '"' + v.slice(0, 20) + '…' + v.slice(-8) + '"(len ' + v.length + ')';
    return '"' + v + '"';
  }
  return String(v);
}

function ok(cond, tag, got, want) {
  __n++;
  if (cond) {
    __ok++;
    OUT("ok " + __n + " " + tag);
  } else {
    __fail++;
    OUT("FAIL " + __n + " " + tag + " got=" + show(got) + " want=" + show(want));
  }
}

function eq(got, want, tag) { ok(got === want, tag, got, want); }

function summary() {
  OUT("summary ok=" + __ok + " fail=" + __fail);
}

// ---------------------------------------------------------------------------
// (1) `s += "ab"` — the form that used to die at 8 191 appends.
// ---------------------------------------------------------------------------
(function () {
  function build(n) {
    var s = "";
    for (var i = 0; i < n; i++) s += "ab";
    return s;
  }
  var s1 = build(1);
  eq(s1, "ab", "two-char-n1-text");
  eq(s1.length, 2, "two-char-n1-len");
  var s100 = build(100);
  eq(s100.length, 200, "two-char-n100-len");
  eq(s100.slice(0, 4), "abab", "two-char-n100-head");
  eq(s100.slice(-4), "abab", "two-char-n100-tail");
  eq(s100.indexOf("ba"), 1, "two-char-n100-indexOf");
  eq(s100 === build(100), true, "two-char-n100-equal");
  eq(s100 < build(101), true, "two-char-n100-less");
  var s5000 = build(5000);
  eq(s5000.length, 10000, "two-char-n5000-len");
  eq(s5000.charCodeAt(0), 97, "two-char-n5000-char0");
  eq(s5000.charCodeAt(9999), 98, "two-char-n5000-charlast");
  eq(isNaN(s5000.charCodeAt(10000)), true, "two-char-n5000-past-end");
  eq(s5000[9997] + s5000[9998] + s5000[9999], "bab", "two-char-n5000-brackets");
  var big = build(20000);              // was: string arena exhausted
  eq(big.length, 40000, "two-char-n20000-len");
  eq(big.slice(0, 6), "ababab", "two-char-n20000-head");
  eq(big.slice(39994), "ababab", "two-char-n20000-tail");
  eq(big.split("a").length, 20001, "two-char-n20000-split");
  eq(big.toUpperCase().slice(0, 2), "AB", "two-char-n20000-upper");
  eq(big.replace("ab", "zz").length, 40000, "two-char-n20000-replace-len");
  eq(big.replace("ab", "zz").charAt(0), "z", "two-char-n20000-replace-head");
  eq(big.indexOf("bb"), -1, "two-char-n20000-absent");
})();

// ---------------------------------------------------------------------------
// (2) `s += "a"` — one unit per append.
// ---------------------------------------------------------------------------
(function () {
  function build(n) {
    var s = "", x = "a";
    for (var i = 0; i < n; i++) s += x;
    return s;
  }
  eq(build(3), "aaa", "one-char-n3-text");
  eq(build(1000).length, 1000, "one-char-n1000-len");
  eq(build(20000).length, 20000, "one-char-n20000-len");
  eq(build(20000).charCodeAt(19999), 97, "one-char-n20000-last");
  eq(build(250).length + build(250).length, 500, "one-char-n250-twice");
})();

// ---------------------------------------------------------------------------
// (3) `s += <number>` — the numeric accumulator (was 164.75 s at 300 000 in
// the VM: the eager path copied the whole prefix on every append).
// ---------------------------------------------------------------------------
(function () {
  function build(n) {
    var s = "";
    for (var i = 0; i < n; i++) s += i;
    return s;
  }
  eq(build(1), "0", "num-n1-text");
  eq(build(2), "01", "num-n2-text");
  eq(build(10), "0123456789", "num-n10-text");
  eq(build(10).length, 10, "num-n10-len");
  eq(build(12), "01234567891011", "num-n12-text");
  eq(build(100).length, 190, "num-n100-len");
  eq(build(100).charCodeAt(189), 57, "num-n100-last-digit");
  var b5000 = build(5000);
  eq(b5000.slice(0, 10), "0123456789", "num-n5000-head");
  eq(b5000.slice(-3), "999", "num-n5000-tail");
  eq(b5000 === build(5000), true, "num-n5000-equal");
  eq(b5000.indexOf("4321"), 4619, "num-n5000-indexOf-early");
  eq(b5000.indexOf("4999") > 0, true, "num-n5000-indexOf-late");
  var b20000 = build(20000);
  eq(b20000.length, 88890, "num-n20000-len");
  eq(b20000.slice(0, 21), "012345678910111213141", "num-n20000-head");
  eq(b20000.slice(-6), "819999", "num-n20000-tail-six");
  // A float accumulator has to keep the Ryū/ECMAScript form.
  var f = "", k;
  for (k = 0; k < 5; k++) f += k / 2;
  eq(f, "00.511.52", "num-float-text");
  var neg = "";
  for (k = 1; k <= 3; k++) neg += -k;
  eq(neg, "-1-2-3", "num-negative-text");
})();

// ---------------------------------------------------------------------------
// (4) `s += true/null/undefined` — every primitive ToString arm.
// ---------------------------------------------------------------------------
(function () {
  var t = "";
  for (var i = 0; i < 3; i++) t += true;
  eq(t, "truetruetrue", "prim-bool-text");
  var nn = "";
  for (var j = 0; j < 3; j++) nn += null;
  eq(nn, "nullnullnull", "prim-null-text");
  var u = "";
  for (var k = 0; k < 3; k++) u += undefined;
  eq(u, "undefinedundefinedundefined", "prim-undef-text");
  var mixed = "";
  mixed += 1; mixed += true; mixed += null; mixed += undefined; mixed += ".";
  eq(mixed, "1truenullundefined.", "prim-mixed-text");
  eq(typeof mixed, "string", "prim-mixed-type");
  // A long prefix keeps the same rendering once the rope path engages.
  var long = "";
  for (var m = 0; m < 300; m++) long += "x";
  var withBool = long + true;
  eq(withBool.length, 304, "prim-long-bool-len");
  eq(withBool.slice(-4), "true", "prim-long-bool-tail");
  var withNum = long + 12345;
  eq(withNum.length, 305, "prim-long-num-len");
  eq(withNum.slice(-5), "12345", "prim-long-num-tail");
})();

// ---------------------------------------------------------------------------
// (5) `+=` inside a function — the caller's value must not be mutated.
// ---------------------------------------------------------------------------
(function () {
  function appendLocal(s, n) {
    for (var i = 0; i < n; i++) s += "!";
    return s;
  }
  var base = "base";
  var out = appendLocal(base, 5000);
  eq(base, "base", "fn-caller-untouched");
  eq(base.length, 4, "fn-caller-len");
  eq(out.length, 5004, "fn-result-len");
  eq(out.slice(0, 4), "base", "fn-result-head");
  eq(out.slice(-2), "!!", "fn-result-tail");
  function appendTwice(s) { s += "a"; s += "b"; return s; }
  eq(appendTwice("z"), "zab", "fn-two-appends");
  eq(appendTwice("z"), "zab", "fn-two-appends-again");
  // An object field, not a local: same rules.
  var box = { s: "" };
  for (var i = 0; i < 4000; i++) box.s += "ab";
  eq(box.s.length, 8000, "fn-field-len");
  eq(box.s.slice(0, 2), "ab", "fn-field-head");
  // A shared reference: appending through one name must not change the other.
  var a1 = "shared", a2 = a1;
  a1 += "x";
  eq(a2, "shared", "fn-alias-untouched");
  eq(a1, "sharedx", "fn-alias-appended");
})();

// ---------------------------------------------------------------------------
// (6) A built string, then sliced / indexed / compared / searched.
// ---------------------------------------------------------------------------
(function () {
  var s = "";
  for (var i = 0; i < 1000; i++) s += (i % 10);
  eq(s.length, 1000, "read-len");
  eq(s.slice(0, 10), "0123456789", "read-slice-head");
  eq(s.slice(990), "0123456789", "read-slice-tail");
  eq(s.slice(495, 505), "5678901234", "read-slice-middle");
  eq(s.charAt(0), "0", "read-charAt");
  eq(s.charCodeAt(9), 57, "read-charCodeAt");
  eq(s[10], "0", "read-bracket");
  eq(s.indexOf("789"), 7, "read-indexOf");
  eq(s.lastIndexOf("789"), 997, "read-lastIndexOf");
  eq(s.includes("456"), true, "read-includes");
  eq(s.startsWith("0123"), true, "read-startsWith");
  eq(s.endsWith("6789"), true, "read-endsWith");
  eq(s.split("").length, 1000, "read-split-empty");
  eq(s.substring(0, 3), "012", "read-substring");
  eq(s.substr(0, 3), "012", "read-substr");
  eq(s === s.slice(0), true, "read-self-equal-slice");
  eq(s < s + "0", true, "read-less-than-extension");
  eq(s > "0123456789", true, "read-greater-than-prefix");
  eq(s.trim().length, 1000, "read-trim");
  eq(JSON.stringify(s).length, 1002, "read-json-len");
  eq(/^0123/.test(s), true, "read-regex-test");
})();

// ---------------------------------------------------------------------------
// (7) Astral text built by concatenation — UTF-16 length must stay exact.
// ---------------------------------------------------------------------------
(function () {
  var s = "";
  for (var i = 0; i < 1000; i++) s += "\u{1F600}";     // U+1F600, a surrogate pair
  eq(s.length, 2000, "astral-len-2-per-append");
  eq(s.charCodeAt(0), 0xd83d, "astral-high-surrogate");
  eq(s.charCodeAt(1), 0xde00, "astral-low-surrogate");
  eq(s.charCodeAt(2), 0xd83d, "astral-second-pair-high");
  eq(s.codePointAt(0), 0x1f600, "astral-code-point");
  eq(s.slice(0, 2), "\u{1F600}", "astral-slice-pair");
  eq(s.slice(0, 1).length, 1, "astral-slice-lone-high");
  eq(s.slice(0, 1).charCodeAt(0), 0xd83d, "astral-slice-lone-high-code");
  eq(s.indexOf("\u{1F600}"), 0, "astral-indexOf");
  eq(s.lastIndexOf("\u{1F600}"), 1998, "astral-lastIndexOf");
  // BMP + Latin-1 + astral mixed: 1 + 1 + 2 units per iteration.
  var m = "";
  for (var j = 0; j < 500; j++) m += "a\u00e9\u{1F600}";
  eq(m.length, 2000, "astral-mixed-len");
  eq(m.charCodeAt(0), 97, "astral-mixed-a");
  eq(m.charCodeAt(1), 233, "astral-mixed-eacute");
  eq(m.charCodeAt(2), 0xd83d, "astral-mixed-high");
  eq(m.slice(0, 4).length, 4, "astral-mixed-slice-len");
  eq(m.toUpperCase().charCodeAt(1), 201, "astral-mixed-upper-eacute");
})();

// ---------------------------------------------------------------------------
// (8) The 1 000 000-character builds, every accumulator form.
// ---------------------------------------------------------------------------
(function () {
  var a = "";
  for (var i = 0; i < 500000; i++) a += "ab";
  eq(a.length, 1000000, "mega-two-char-len");
  eq(a.slice(0, 2), "ab", "mega-two-char-head");
  eq(a.slice(-2), "ab", "mega-two-char-tail");
  eq(a.charAt(999999), "b", "mega-two-char-last-char");
  eq(a.indexOf("zz"), -1, "mega-two-char-absent");
  eq(a.slice(250000, 250002), "ab", "mega-two-char-middle");

  var b = "";
  for (var j = 0; j < 1000000; j++) b += "x";
  eq(b.length, 1000000, "mega-one-char-len");
  eq(b.charCodeAt(0), 120, "mega-one-char-first");
  eq(b.charCodeAt(999999), 120, "mega-one-char-last");
  eq(b === a, false, "mega-one-char-not-equal");

  var c = "";
  for (var k = 0; k < 300000; k++) c += k;      // 1 688 890 units
  eq(c.length, 1688890, "mega-numeric-len");
  eq(c.slice(0, 2), "01", "mega-numeric-head");
  eq(c.slice(-1), "9", "mega-numeric-tail");

  // `s += s` doubling to 1 M characters.
  var d = "0123456789";
  while (d.length < 1000000) d += d;
  eq(d.length, 1310720, "mega-double-len");
  eq(d.slice(0, 10), "0123456789", "mega-double-head");
  eq(d.slice(-10), "0123456789", "mega-double-tail");
  eq(d.slice(500000, 500010), "0123456789", "mega-double-middle");
})();

// ---------------------------------------------------------------------------
// (9) `repeat` / `padStart` / `padEnd` on long results.
// ---------------------------------------------------------------------------
(function () {
  eq("ab".repeat(5), "ababababab", "repeat-small");
  eq("ab".repeat(500000).length, 1000000, "repeat-1m-len");
  eq("ab".repeat(500000).slice(0, 4), "abab", "repeat-1m-head");
  eq("ab".repeat(500000) === "ab".repeat(500000), true, "repeat-1m-equal");
  eq("x".padStart(7, "-"), "------x", "padstart-small");
  eq("x".padStart(1000000, "-").length, 1000000, "padstart-1m-len");
  eq("x".padStart(1000000, "-").slice(-1), "x", "padstart-1m-tail");
  eq("x".padEnd(1000000, "-").length, 1000000, "padend-1m-len");
  eq("x".padEnd(1000000, "-").slice(0, 1), "x", "padend-1m-head");
  // Built then padded.
  var built = "";
  for (var i = 0; i < 1000; i++) built += "y";
  eq(built.padStart(1005, ".").length, 1005, "padstart-built-len");
  eq(built.repeat(1000).length, 1000000, "repeat-built-len");
})();

// ---------------------------------------------------------------------------
// (10) A string key built by concatenation, used in Map/Set across churn.
// ---------------------------------------------------------------------------
(function () {
  var m = new Map();
  var key = "";
  for (var i = 0; i < 500; i++) key += "k";
  m.set(key, 42);
  eq(m.size, 1, "map-concat-key-size");
  eq(m.get(key), 42, "map-concat-key-get-same-object");
  eq(m.get("k".repeat(500)), 42, "map-concat-key-get-fresh-equal");
  eq(m.has("k".repeat(500)), true, "map-concat-key-has");
  // Churn the heap so a moving/compacting collector runs, then use the key.
  for (var j = 0; j < 5000; j++) ({ a: j, b: "s" + j });
  eq(m.get(key), 42, "map-concat-key-get-after-churn");
  eq(m.has(key), true, "map-concat-key-has-after-churn");
  var keys = 0, matched = false;
  m.forEach(function (v, k) { keys++; if (k === key) matched = true; });
  eq(keys, 1, "map-concat-key-foreach-count");
  eq(matched, true, "map-concat-key-foreach-text");
  var set = new Set();
  var skey = "";
  for (var k = 0; k < 300; k++) skey += "z";
  set.add(skey);
  set.add("z".repeat(300));                 // equal text: same element
  eq(set.size, 1, "set-concat-key-size");
  for (var c = 0; c < 5000; c++) ({ q: c });
  eq(set.has(skey), true, "set-concat-key-has-after-churn");
  eq(set.has("z".repeat(300)), true, "set-concat-key-has-fresh-after-churn");
  // A key built by concat, then extended: the map must not see the extension.
  var grow = "start";
  m.set(grow, 1);
  grow += "-more";
  eq(m.has("start"), true, "map-grown-key-old-text");
  eq(m.has(grow), false, "map-grown-key-new-text-absent");
  eq(m.set(grow, 2).size, 3, "map-grown-key-size");
})();

// ---------------------------------------------------------------------------
// (11) `s += s` from several seeds, and `s = s + s + s`.
// ---------------------------------------------------------------------------
(function () {
  var s = "ab";
  for (var i = 0; i < 10; i++) s += s;
  eq(s.length, 2048, "double-seed-len");
  eq(s.slice(0, 4), "abab", "double-seed-head");
  eq(s.slice(-4), "abab", "double-seed-tail");
  var t = "x";
  t = t + t + t;
  eq(t, "xxx", "triple-add-text");
  t = t + t + t;
  eq(t.length, 9, "triple-add-len");
  var u = "a";
  for (var j = 0; j < 12; j++) u = u + u + u;
  eq(u.length, 531441, "triple-loop-len");
  eq(u.charCodeAt(0), 97, "triple-loop-char");
})();

// ---------------------------------------------------------------------------
// (12) Number formatting into a built string.
// ---------------------------------------------------------------------------
(function () {
  function fmt(v) { var s = ""; for (var i = 0; i < 400; i++) s += "."; return s + v; }
  eq(fmt(-0), ".".repeat(400) + "0", "fmt-negative-zero");
  eq(fmt(0), ".".repeat(400) + "0", "fmt-zero");
  eq(fmt(NaN), ".".repeat(400) + "NaN", "fmt-nan");
  eq(fmt(Infinity), ".".repeat(400) + "Infinity", "fmt-infinity");
  eq(fmt(-Infinity), ".".repeat(400) + "-Infinity", "fmt-neg-infinity");
  eq(fmt(1e21), ".".repeat(400) + "1e+21", "fmt-1e21");
  eq(fmt(0.1), ".".repeat(400) + "0.1", "fmt-0.1");
  eq(fmt(0.1 + 0.2), ".".repeat(400) + "0.30000000000000004", "fmt-float-sum");
  eq(fmt(1 / 3), ".".repeat(400) + "0.3333333333333333", "fmt-third");
  eq(fmt(-1e-7), ".".repeat(400) + "-1e-7", "fmt-tiny");
  eq(fmt(123456789012345678901234), ".".repeat(400) + "1.2345678901234569e+23", "fmt-big-int-valued-float");
  eq("" + (-0), "0", "fmt-empty-plus-negative-zero");
  eq(String(-0), "0", "fmt-string-negative-zero");
  eq(-0 + "", "0", "fmt-negative-zero-left");
  eq(String(1e21), "1e+21", "fmt-string-1e21");
})();

// ---------------------------------------------------------------------------
// (13) `Array.prototype.join` building, and += into an array element.
// ---------------------------------------------------------------------------
(function () {
  var parts = [];
  for (var i = 0; i < 5000; i++) parts.push("ab");
  var joined = parts.join("");
  eq(joined.length, 10000, "join-len");
  eq(joined.slice(0, 4), "abab", "join-head");
  eq(joined === joined.split("").join(""), true, "join-roundtrip");
  var withSep = parts.join(",");
  eq(withSep.length, 14999, "join-sep-len");
  eq(withSep.slice(0, 5), "ab,ab", "join-sep-head");
  var acc = "";
  var box = ["", "", ""];
  for (var j = 0; j < 500; j++) { box[j % 3] += "x"; acc += "y"; }
  eq(box[0].length, 167, "join-element-append-a");
  eq(box[1].length, 167, "join-element-append-b");
  eq(box[2].length, 166, "join-element-append-c");
  eq(acc.length, 500, "join-acc-len");
})();

// ---------------------------------------------------------------------------
// (14) Identity and interning: equality is by text, never by payload.
// ---------------------------------------------------------------------------
(function () {
  var a = "ab", b = "a" + "b";
  eq(a === b, true, "intern-literal-vs-concat");
  eq(a == b, true, "intern-loose");
  var c = "";
  c += "a"; c += "b";
  eq(c === "ab", true, "intern-built-vs-literal");
  var m = new Map();
  m.set(a, 1);
  m.set(b, 2);
  eq(m.size, 1, "intern-map-one-entry");
  eq(m.get(c), 2, "intern-map-updated");
  var d = "", e = "";
  for (var i = 0; i < 100; i++) { d += "p"; e += "p"; }
  eq(d === e, true, "intern-two-builds-equal");
  eq(d.length === e.length, true, "intern-two-builds-len");
  var o = { k: d };
  eq(o.k === e, true, "intern-field-equal");
})();

// ---------------------------------------------------------------------------
// (15) Equal strings from different paths, and order/repeatability.
// ---------------------------------------------------------------------------
(function () {
  var one = "", two = "";
  for (var i = 0; i < 300; i++) one += "abc";
  for (var j = 0; j < 900; j++) two += "abc".charAt(j % 3);
  eq(one.length, two.length, "paths-len-equal");
  eq(one === two, true, "paths-text-equal");
  eq(one.charCodeAt(299), two.charCodeAt(299), "paths-code-equal");
  // Order is preserved across every append: a checksum that moves if any
  // character is dropped, duplicated or reordered.
  var h = 0, s = "";
  for (var k = 0; k < 2000; k++) { s += k % 7; h = (h * 31 + (k % 7)) | 0; }
  var h2 = 0;
  for (var q = 0; q < s.length; q++) h2 = (h2 * 31 + (s.charCodeAt(q) - 48)) | 0;
  eq(h, h2, "paths-order-checksum");
  eq(s.length, 2000, "paths-order-len");
  eq(s.slice(0, 14), "01234560123456", "paths-order-head");
  eq(s.slice(-7), "5601234", "paths-order-tail");
})();

summary();
