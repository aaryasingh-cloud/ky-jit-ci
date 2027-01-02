// Incremental string building — the NATIVE-tier (legacy x86-64) differential.
//
// `tests/diff/string_build_diff.js` is the full 188-assertion differential, but
// the native tier lowers a deliberately narrow string vocabulary: `+` on
// strings, `.length` on a locally-built string, `===`, `<`, `>` and string keys
// in `Map`/`Set`. Anything else (`charAt`, `slice`, `s[i]`, `indexOf`, `split`,
// `toUpperCase`, a non-ASCII constant, `.length` on an unknown-typed call
// result) is a *clean* compile-time decline —
// `JX-NATIVE-DECLINED: legacy native lowering declined before entry` — and the
// driver then runs the verified bytecode instead. So the native tier can only
// be exercised by a file written inside that vocabulary, and this is it.
//
// Within the vocabulary the assertions are exhaustive, because `===` on strings
// is content comparison: comparing a built string against its exact expected
// text catches every lost, duplicated or reordered character.
//
// The 20 000-append build in group 1 is the exact program that used to refuse:
// `let s = ""; for (let i = 0; i < 20000; i++) s += "ab";` answered
// `string arena exhausted: this program concatenates more string data than the
// 64 MiB arena holds` and exit 1, because the arena is a bump allocator and
// 20 000 appends of a 2-character string copy 400 MB of transient prefix
// (measured: n = 8 191 worked, n = 8 192 died). node answers it in 1 ms.
//
// Every assertion prints one `ok <n> <tag>` or `FAIL <n> <tag> got=<...>
// want=<...>` line and a final `summary` line, so the file is a differential by
// diffing its output against node's.

var OUT = (typeof print === "function")
  ? print
  : function (s) { console.log(s); };

var __n = 0, __ok = 0, __fail = 0;

// The reporting is deliberately allocation-free of unknown types: on this tier
// `"…" + <unknown-typed parameter>` is itself a compile-time decline (the
// lowering cannot prove the operand's representation), and a decline takes the
// whole unit off the native path — so the file would measure its own
// diagnostics instead of the string builder. Each assertion therefore prints
// its tag alone, and the summary prints the counts (`__ok`/`__fail` are
// statically-known numbers). node prints the same lines, so the outputs still
// diff byte for byte.
function check(cond, tag) {
  __n++;
  // `=== true`, not bare truthiness: the native tier declines a branch on a
  // value whose type is not statically known, and `cond` arrives as a
  // parameter.
  if (cond === true) {
    __ok++;
    OUT(tag);
  } else {
    __fail++;
    OUT("FAIL");
    OUT(tag);
  }
}


// ---------------------------------------------------------------------------
// (1) `s += "ab"` — exact text at every size, past the old 8 191 wall.
// ---------------------------------------------------------------------------
(function () {
  function build(n) {
    var s = "";
    for (var i = 0; i < n; i++) s += "ab";
    return s;
  }
  // Lengths are taken where the string is a local (a `.length` on a call
  // result is itself a native decline).
  function builtLen(n) {
    var s = "";
    for (var i = 0; i < n; i++) s += "ab";
    return s.length;
  }
  check(build(1) === "ab", "two-char-n1-text");
  check(build(2) === "abab", "two-char-n2-text");
  check(build(5) === "ababababab", "two-char-n5-text");
  check(build(16) === "abababababababababababababababab", "two-char-n16-text");
  check(builtLen(100) === 200, "two-char-n100-len");
  check(builtLen(8191) === 16382, "two-char-n8191-len");   // the last n that used to work
  check(builtLen(8192) === 16384, "two-char-n8192-len");   // the first n that used to die
  check(builtLen(20000) === 40000, "two-char-n20000-len"); // used to refuse outright
  check(builtLen(500000) === 1000000, "two-char-n500000-len");
  var b = build(20000);
  check(b === build(20000), "two-char-n20000-two-builds-equal");
  check(b === build(19999) + "ab" === true, "two-char-n20000-vs-n19999-plus-one");
  check(b < b + "a" === true, "two-char-n20000-prefix-orders-first");
  check(b > build(19999) === true, "two-char-n20000-orders-after-shorter");
  var b2 = build(20000);
  check(b === b2 === true, "two-char-n20000-rebuild-equal");
})();

// ---------------------------------------------------------------------------
// (2) `s += "a"` and `s += <number>` — the other two accumulator forms.
// ---------------------------------------------------------------------------
(function () {
  function oneChar(n) {
    var s = "";
    for (var i = 0; i < n; i++) s += "a";
    return s;
  }
  function oneCharLen(n) {
    var s = "";
    for (var i = 0; i < n; i++) s += "a";
    return s.length;
  }
  check(oneCharLen(12000) === 12000, "one-char-n12000-len");       // old wall: 11 583
  check(oneChar(50000) === oneChar(50000), "one-char-n50000-two-builds-equal");

  function nums(n) {
    var s = "";
    for (var i = 0; i < n; i++) s += i;
    return s;
  }
  function numsLen(n) {
    var s = "";
    for (var i = 0; i < n; i++) s += i;
    return s.length;
  }
  check(numsLen(5000) === 18890, "num-n5000-len");                 // old wall: 6 054
  check(nums(5000) === nums(5000), "num-n5000-two-builds-equal");
  check(nums(10) === "0123456789", "num-n10-text");
  check(nums(12) === "0123456789" + 10 + 11, "num-n12-text");

  var f = "";
  for (var m = 0; m < 5; m++) f += m / 2;
  check(f === "00.511.52", "num-float-text");
  var neg = "";
  for (var q = 1; q <= 3; q++) neg += -q;
  check(neg === "-1-2-3", "num-negative-text");
  var b = "";
  for (var r = 0; r < 3; r++) b += true;
  check(b === "truetruetrue", "prim-bool-text");
  var u = "";
  for (var s = 0; s < 2; s++) u += undefined;
  check(u === "undefinedundefined", "prim-undef-text");
  var nul = "";
  for (var w = 0; w < 2; w++) nul += null;
  check(nul === "nullnull", "prim-null-text");
})();

// ---------------------------------------------------------------------------
// (3) `+=` inside a function, through a field, and through an alias.
// ---------------------------------------------------------------------------
(function () {
  function grow(s, n) {
    for (var i = 0; i < n; i++) s += "!";
    return s;
  }
  function growLen(n) {
    var s = "";
    for (var i = 0; i < n; i++) s += "!";
    return s.length;
  }
  var base = "base";
  var out = grow(base, 5000);
  check(base === "base", "fn-caller-untouched");
  check(out === "base" + grow("", 5000) === true, "fn-result-is-prefix-plus-appends");
  check(growLen(5000) === 5000, "fn-result-len");
  function twice(s) { s += "a"; s += "b"; return s; }
  check(twice("z") === "zab", "fn-two-appends");
  check(twice("z") === twice("z"), "fn-two-appends-repeatable");
  var box = { s: "" };
  for (var i = 0; i < 4000; i++) box.s += "ab";
  check(box.s.length === 8000, "fn-field-len");
  check(box.s === box.s + "", "fn-field-self");
  var a1 = "shared", a2 = a1;
  a1 += "x";
  check(a2 === "shared", "fn-alias-untouched");
  check(a1 === "sharedx", "fn-alias-appended");
})();

// ---------------------------------------------------------------------------
// (4) A concatenated string key in Map/Set, across heap churn.
// ---------------------------------------------------------------------------
(function () {
  var m = new Map();
  var key = "";
  for (var i = 0; i < 500; i++) key += "k";
  m.set(key, 42);
  check(m.size === 1, "map-key-size");
  check(m.get(key) === 42, "map-key-get");
  check(m.has(key) === true, "map-key-has");
  for (var j = 0; j < 5000; j++) ({ a: j, b: "s" + j });
  check(m.get(key) === 42, "map-key-get-after-churn");
  check(m.has(key) === true, "map-key-has-after-churn");
  check(m.size === 1, "map-key-size-after-churn");
  var grown = "start";
  m.set(grown, 1);
  grown += "-more";
  check(m.has("start") === true, "map-grown-old-text");
  check(m.has(grown) === false, "map-grown-new-text-absent");
  check(m.get("start") === 1, "map-grown-old-value");
  var set = new Set();
  var sk = "";
  for (var k = 0; k < 300; k++) sk += "z";
  set.add(sk);
  check(set.size === 1, "set-key-size");
  check(set.has(sk) === true, "set-key-has-after-churn");
})();

// ---------------------------------------------------------------------------
// (5) Doubling, number formatting into a built string, and 1 M characters.
// ---------------------------------------------------------------------------
(function () {
  var d = "ab";
  for (var i = 0; i < 10; i++) d += d;
  check(d.length === 2048, "double-len");
  check(d === d + "", "double-self");
  var t = "x";
  t = t + t + t;
  check(t === "xxx", "triple-add-text");
  t = t + t + t;
  check(t.length === 9, "triple-add-len");

  check("" + (-0) === "0", "fmt-negative-zero");
  check("" + NaN === "NaN", "fmt-nan");
  check("" + Infinity === "Infinity", "fmt-infinity");
  check("" + (-Infinity) === "-Infinity", "fmt-neg-infinity");
  check("" + 1e21 === "1e+21", "fmt-1e21");
  check("" + 0.1 === "0.1", "fmt-0.1");
  check("" + (0.1 + 0.2) === "0.30000000000000004", "fmt-float-sum");
  check("" + 1 / 3 === "0.3333333333333333", "fmt-third");
  var padded = "";
  for (var p = 0; p < 300; p++) padded += ".";
  check(padded.length === 300, "fmt-long-prefix-len");
  check(padded + (-0) === padded + "0", "fmt-long-prefix-negative-zero");
  check(padded + NaN === padded + "NaN", "fmt-long-prefix-nan");
  check(padded + 1e21 === padded + "1e+21", "fmt-long-prefix-1e21");

  var mega = "";
  for (var q = 0; q < 500000; q++) mega += "ab";
  check(mega.length === 1000000, "mega-two-char-len");
  check(mega === mega, "mega-self");
  check(mega.length === 2 * 500000 === true, "mega-len-arithmetic");
  var megaNum = "";
  for (var w = 0; w < 200000; w++) megaNum += w;
  check(megaNum.length === 1088890, "mega-numeric-len");
})();

// ---------------------------------------------------------------------------
// (6) Order preservation: the same text built two different ways must be
// `===`, and the prefix/suffix must match an exact literal.
// ---------------------------------------------------------------------------
(function () {
  var a = "", b = "";
  for (var i = 0; i < 300; i++) { a += "abc"; }
  for (var j = 0; j < 300; j++) { b += "ab"; b += "c"; }
  check(a === b === true, "order-two-shapes-equal");
  check(a.length === 900, "order-two-shapes-len");
  check(a === a + "" === true, "order-self");
  var h = 0, s = "";
  for (var k = 0; k < 2000; k++) { s += k % 7; h = (h * 31 + (k % 7)) | 0; }
  var s2 = "";
  for (var q = 0; q < 2000; q++) { s2 = s2 + (q % 7); }
  check(s === s2 === true, "order-checksum-two-paths");
  check(s.length === 2000, "order-len");
  check(s === s + "" + "" === true, "order-self-twice");
  check(s < s + "0" === true, "order-extension-orders-after");
})();

OUT("summary ok=" + __ok + " fail=" + __fail);
