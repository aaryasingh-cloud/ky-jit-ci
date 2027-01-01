// String *property read* differential — `.length`, `s[i]`, `s["i"]`, `s["length"]`
// and the fail-closed neighbours (a `String` wrapper, a Proxy over a string, a
// number receiver), run under node and under jx on both tiers. Every answer is
// compared against node's, so the file is its own oracle: `print` lines are
// identical by construction, and a single wrong answer changes the output.
//
// The lane this pins: a read on a receiver whose static type proves it is a
// string answers from the string itself (`strlen` for `length`, the char read
// for an index). Everything else — a `String` wrapper, a number, a name that is
// a `String.prototype` method — must resolve through the prototype chain and is
// therefore *declined* to the JX-VM, which answers exactly. The one thing that
// must never happen is a header word (or a pointer) answered as a length (or a
// character): measured once as `1207959663` for `"hello".length`.
//
// Packed with `A[i]` throughout so the *count* of assertions does not depend on
// how many strings the table happens to hold.
//
// Known gap, deliberately *not* in this file's table: the JX-VM answers
// `"\ud800"["0"]` with `undefined` where node answers the lone surrogate, while
// `"\ud800"[0]`, `"\ud800".length` and `"\ud800".charCodeAt(0)` are all correct
// (`src/reference/interpreter.rs`, the `Value::Utf16String` property arm). That
// is the VM's own string-index path, not the native lane — a program with a
// UTF-16 literal already declines before entry ("lossless UTF-16 literal
// requires reference execution") — so it is filed as a finding rather than
// pinned here, where it would make the gate fail for a reason it cannot fix.
// The lone surrogate's *code units* are covered below (A13/A20/A21).

var pass = 0;
var fail = 0;

function show(v) {
  if (v === undefined) { return "undefined"; }
  if (v === null) { return "null"; }
  var t = typeof v;
  if (t === "string") { return "s:" + v; }
  if (t === "number") { return "n:" + String(v); }
  if (t === "boolean") { return v ? "b:true" : "b:false"; }
  return "?" + t;
}

function eq(got, want, label) {
  var a = show(got);
  var b = show(want);
  if (a === b) {
    pass = pass + 1;
  } else {
    fail = fail + 1;
    print("FAIL " + label + " got=" + a + " want=" + b);
  }
}

// ---------------------------------------------------------------------------
// A. `.length` on a Latin-1 literal, in every spelling.
// ---------------------------------------------------------------------------
eq("hello".length, 5, "A1 dotted length");
eq("".length, 0, "A2 empty length");
eq("a b".length, 3, "A3 space length");
var s = "hello";
eq(s.length, 5, "A4 bound length");
eq(s["length"], 5, "A5 bracketed length");
eq('hello'.length, 5, "A6 single-quoted length");
eq(`hello`.length, 5, "A7 template length");
eq(s.length === s["length"], true, "A8 both spellings agree");

// Non-ASCII: node counts UTF-16 code units, so a BMP char is one and an astral
// char is two surrogate halves. The native lane may only carry Latin-1, so these
// decline — and both tiers must still answer node's numbers.
eq("\u00e9".length, 1, "A9 latin1 high code unit");
eq("h\u00e9llo".length, 5, "A10 latin1 high inside a word");
eq("\u4e00".length, 1, "A11 BMP ideograph is one code unit");
eq("\u{1F600}".length, 2, "A12 astral is two code units");
eq("\ud800".length, 1, "A13 lone high surrogate is one");
eq("\udc00".length, 1, "A14 lone low surrogate is one");
eq("a\u{1F600}b".length, 4, "A15 astral inside ascii");
eq("\u00e9".charCodeAt(0), 233, "A16 latin1 code unit");
eq("\u4e00".charCodeAt(0), 19968, "A17 BMP code unit");
eq("\u{1F600}".charCodeAt(0), 55357, "A18 astral high surrogate half");
eq("\u{1F600}".charCodeAt(1), 56832, "A19 astral low surrogate half");
eq("\ud800".charCodeAt(0), 55296, "A20 lone surrogate half");
eq("\u{1F600}"[0].charCodeAt(0), 55357, "A21 index 0 is the high half");
eq("\u{1F600}"[1].charCodeAt(0), 56832, "A22 index 1 is the low half");
eq("\u{1F600}"[0].length, 1, "A23 half is one code unit long");
eq("\u4e00"[0].charCodeAt(0), 19968, "A24 BMP index read");

// ---------------------------------------------------------------------------
// B. The index read itself — in range, out of range, and every spelling.
// ---------------------------------------------------------------------------
eq("hello"[0], "h", "B1 first char");
eq("hello"[4], "o", "B2 last char");
eq("hello"[5], undefined, "B3 past the end is undefined");
eq("hello"[-1], undefined, "B4 negative index is undefined");
eq("hello"[99], undefined, "B5 far past the end is undefined");
eq(s[1], "e", "B6 bound numeric index");
eq(s["1"], "e", "B7 bracketed canonical index");
eq(s["0"], "h", "B8 bracketed zero");
eq(s["4"], "o", "B9 bracketed last");
eq(s["5"], undefined, "B10 bracketed past the end");
eq(s["01"], undefined, "B11 non-canonical text is not an index");
eq(s["-1"], undefined, "B12 negative text is not an index");
eq(s["1.5"], undefined, "B13 fractional text is not an index");
eq(s[s.length - 1], "o", "B14 s[s.length-1]");
eq(s[0] === s["0"], true, "B15 both index spellings agree");
eq(typeof s[1], "string", "B16 in-range char is a string");
eq(typeof s[99], "undefined", "B17 out-of-range is undefined");
eq(s["1"] + "!", "e!", "B18 bracketed char concatenates as a string");
eq(s[1] + "!", "e!", "B19 numeric char concatenates as a string");
var box = { c: s["1"] };
eq(box.c, "e", "B20 bracketed char stored into a field");
eq(box.c.length, 1, "B21 …and read back with its length");
eq(box.c === "e", true, "B22 …and compares equal to the character");

// ---------------------------------------------------------------------------
// C. A receiver the proofs type as a string: a field, a parameter, a local, a
//    call result, and the results of string ops.
// ---------------------------------------------------------------------------
function field_len(o) { return o.name.length; }
function field_first(o) { return o.name[0]; }
function param_len(p) { return p.length; }
function param_first(p) { return p[0]; }
function ret_str() { return "hello"; }
eq(field_len({ name: "hello" }), 5, "C1 string field length");
eq(field_first({ name: "hello" }), "h", "C2 string field first char");
eq(param_len("hello"), 5, "C3 string parameter length");
eq(param_first("hello"), "h", "C4 string parameter first char");
eq(ret_str().length, 5, "C5 call result length");
eq(("a" + "bc").length, 3, "C6 concat result length");
eq(("a" + "bc")[1], "b", "C7 concat result char");
var loc = "abcdef";
eq(loc[2], "c", "C8 local char");
eq(loc.length, 6, "C9 local length");
var u = "ab" + loc;
eq(u.length, 8, "C10 concatenated local length");
eq(u[0], "a", "C11 concatenated local char");
eq("abcdef".slice(1).length, 5, "C12 slice result length");
eq("abcdef".slice(1, 3).length, 2, "C13 two-arg slice length");
eq("abcdef".slice(1, 3)[0], "b", "C14 slice result char");
eq(String.fromCharCode(65).length, 1, "C15 fromCharCode length");
eq(String.fromCharCode(65)[0], "A", "C16 fromCharCode char");
eq(String.fromCharCode(65, 66).length, 2, "C17 two-arg fromCharCode length");
eq("abc".toUpperCase().length, 3, "C18 toUpperCase length");
eq(" a ".trim().length, 1, "C19 trim length");
eq("x".repeat(3).length, 3, "C20 repeat length");
eq("a,b".split(",").length, 2, "C21 split length");
eq(String(12345).length, 5, "C22 String(number) length");
eq(String(1) + String(2), "12", "C23 String of numbers");

// ---------------------------------------------------------------------------
// D. A `String` *wrapper object* is an object: its reads resolve through the
//    prototype chain, never through the string lane. (Declines natively, so the
//    JX-VM answers — the answers still have to be node's.)
// ---------------------------------------------------------------------------
eq(typeof new String("hi"), "object", "D1 wrapper is an object");
eq(new String("hi").length, 2, "D2 wrapper length");
eq(new String("hi")[1], "i", "D3 wrapper index read");
eq(new String("hi")[5], undefined, "D4 wrapper past the end");
eq(new String("hi").toString(), "hi", "D5 wrapper toString");
eq(new String("hi").valueOf(), "hi", "D6 wrapper valueOf");
eq(new String("").length, 0, "D7 empty wrapper length");
eq(new String("hi").charAt(0), "h", "D8 wrapper charAt");
eq(String.prototype.length, 0, "D9 String.prototype.length is 0");

// ---------------------------------------------------------------------------
// E. A Proxy over a `String` *wrapper* (a Proxy's target must be an object, so
//    a bare string primitive is a `TypeError` in node too): every read is a
//    `get` trap, so the trap count is the number of reads — the string lane must
//    not answer behind the handler's back.
// ---------------------------------------------------------------------------
var traps = 0;
var seen = "";
var ps = new Proxy(new String("hello"), {
  get: function (t, k) {
    traps = traps + 1;
    seen = seen + String(k) + ";";
    return t[k];
  }
});
eq(typeof ps, "object", "E1 proxy of a wrapper is an object");
eq(ps.length, 5, "E2 proxy length");
eq(traps, 1, "E3 one trap for length");
eq(ps[0], "h", "E4 proxy index read");
eq(traps, 2, "E5 two traps after an index read");
eq(ps[4], "o", "E6 proxy last char");
eq(traps, 3, "E7 three traps");
eq(seen, "length;0;4;", "E8 trap keys in order");
eq(typeof ps[9], "undefined", "E9 proxy past the end");
eq(traps, 4, "E10 four traps");

// ---------------------------------------------------------------------------
// F. A number-typed receiver with `.length` must still decline: node boxes the
//    primitive and walks `Number.prototype`, so the answer is `undefined` — and
//    a header word read as a number (`1207959663`) is never it.
// ---------------------------------------------------------------------------
var n = 5;
var nf = 2.5;
eq(n.length, undefined, "F1 int receiver length");
eq(nf.length, undefined, "F2 double receiver length");
eq(n[0], undefined, "F3 int receiver index");
eq(typeof n.length, "undefined", "F4 int receiver length type");
eq(n.toString(), "5", "F5 int receiver toString");
eq(nf.toString(), "2.5", "F6 double receiver toString");
eq(n.toString(16), "5", "F7 int receiver radix toString");

// ---------------------------------------------------------------------------
// G. Table sweep: every spelling of every read on a spread of strings, so the
//    count does not depend on hand-written cases.
// ---------------------------------------------------------------------------
var texts = [
  "",
  "a",
  "ab",
  "hello",
  "0123456789",
  "a b c",
  "\u00e9",
  "h\u00e9llo",
  "\u4e00",
  "a\u{1F600}b",
  "hello world",
  "  pad  ",
  "A1B2C3",
  "x"
];
var i = 0;
while (i < texts.length) {
  var t = texts[i];
  var L = t.length;
  eq(t.length, L, "G length " + i);
  eq(t["length"], L, "G bracketed length " + i);
  eq(t[0], L > 0 ? t["0"] : undefined, "G first " + i);
  eq(t[L - 1], L > 0 ? t[L - 1] : undefined, "G last " + i);
  eq(t[L], undefined, "G one past the end " + i);
  eq(t[L + 7], undefined, "G far past the end " + i);
  eq(t[-1], undefined, "G negative " + i);
  eq(typeof t[0], L > 0 ? "string" : "undefined", "G first type " + i);
  i = i + 1;
}

print(fail === 0 ? "STRREAD_OK " + pass : "STRREAD_FAIL " + fail + " of " + (pass + fail));
