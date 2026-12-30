// String semantics are measured in **UTF-16 code units**, and this file is the
// differential that says so on every tier.
//
// Why it exists: the native (compiled) string representation is a pointer to
// NUL-terminated bytes and `ConstString` embeds **UTF-8**, while `jx_str_length`
// is a `strlen` and `jx_str_charat` indexes bytes. For ASCII a byte, a UTF-16
// code unit and a code point are the same thing, so every native answer is
// exact; for anything else they are not, and the compiled tier used to answer
// a wrong value (measured against the JX-VM and node v22.24.0):
//
//   function f(s){return s.length;} f("a😀b")     6   node 4
//   var y = "é" + "z"; y.length                   3   node 2
//   var y = "元" + "z"; y.length                   4   node 2
//   var x = "😀"; x[0].length                     4   node 1
//   var x = "é"; x[0].length                      2   node 1
//   var x = "a😀b"; x[3]                          undefined  node "b"
//
// The fix is fail-closed: a text that is not ASCII cannot become a native
// value, so the unit declines and the JX-VM — which carries UTF-16 exactly —
// answers. A *static* fold that never materialises a value stays exact and
// stays on the compiled tier (`"héllo".length` is 5 code units).
//
// This file therefore runs on the declined tier (tier1/vm) by construction:
// it carries astral and lone-surrogate text, and every `String.prototype`
// method it uses is a method read, which the native lowering refuses. Run it
// under node, under jx, and under `jx --tier=vm-only` — all three must print
// the same lines and the same final count.
//
//     node  string_unicode_code_units.js   (with globalThis.print = console.log)
//     jx    string_unicode_code_units.js
//     jx --tier=vm-only string_unicode_code_units.js

var fails = 0;
var count = 0;

function chk(label, actual, expected) {
  count++;
  if (actual !== expected || (expected === 0 && 1 / actual !== 1 / expected)) {
    fails++;
    print("FAIL " + label + ": got " + show(actual) + " want " + show(expected));
  }
}

function show(v) {
  if (v === undefined) return "undefined";
  if (typeof v === "string") return JSON.stringify(v) + "/" + v.length;
  return String(v);
}

// ---------------------------------------------------------------------------
// A. `.length` counts UTF-16 code units, on every way a string reaches a read.
// ---------------------------------------------------------------------------

var ascii = "abc";
var latin1 = "héllo";          // é is U+00E9, one code unit
var bmp = "元美";               // U+5143 U+7F8E, one code unit each
var astral = "😀";              // U+1F600, TWO code units
var rocket = "🚀";              // U+1F680, two code units
var lone_hi = "\uD800";
var lone_lo = "\uDC00";
var mixed = "A😀é中🚀Z";        // 1+2+1+1+2+1 = 8

chk("A01 ascii.length", ascii.length, 3);
chk("A02 latin1.length", latin1.length, 5);
chk("A03 bmp.length", bmp.length, 2);
chk("A04 astral.length", astral.length, 2);
chk("A05 rocket.length", rocket.length, 2);
chk("A06 lone_hi.length", lone_hi.length, 1);
chk("A07 lone_lo.length", lone_lo.length, 1);
chk("A08 mixed.length", mixed.length, 8);
chk("A09 empty.length", "".length, 0);
chk("A10 literal astral", "a😀b".length, 4);
chk("A11 literal latin1", "héllo".length, 5);
chk("A12 literal bmp", "元美".length, 2);
chk("A13 literal rocket", "🚀🚀".length, 4);
chk("A14 literal mixed", "A😀é中🚀Z".length, 8);

// The same count through a *runtime* string: a parameter, a concat, a char.
function len_of(s) { return s.length; }
chk("A15 param astral", len_of("a😀b"), 4);
chk("A16 param latin1", len_of("héllo"), 5);
chk("A17 param bmp", len_of("元美"), 2);
chk("A18 param lone_hi", len_of("\uD800"), 1);
chk("A19 param ascii", len_of("abc"), 3);
chk("A20 param mixed", len_of(mixed), 8);
chk("A21 concat astral", ("😀" + "z").length, 3);
chk("A22 concat latin1", ("é" + "z").length, 2);
chk("A23 concat bmp", ("元" + "z").length, 2);
chk("A24 concat ascii", ("ab" + "cd").length, 4);
chk("A25 concat astral+astral", ("😀" + "🚀").length, 4);
chk("A26 concat param", (len_of("😀") === 2 ? "a😀b" : "x").length, 4);
chk("A27 char length", astral[0].length, 1);
chk("A28 char length latin1", "é"[0].length, 1);
chk("A29 char length bmp", "元"[0].length, 1);
chk("A30 slice length", mixed.slice(1, 3).length, 2);
chk("A31 slice astral whole", astral.slice(0, 2).length, 2);
chk("A32 slice astral half", astral.slice(0, 1).length, 1);
chk("A33 repeat length", "😀".repeat(3).length, 6);
chk("A34 repeat ascii", "ab".repeat(3).length, 6);
chk("A35 padStart length", "😀".padStart(4, "0").length, 4);
chk("A36 padEnd length", "😀".padEnd(4, "a").length, 4);
chk("A37 toUpperCase length", "ß".toUpperCase().length, 2);
chk("A38 toUpperCase ascii", "ab".toUpperCase().length, 2);
chk("A39 split astral", "a😀b".split("").length, 4);
chk("A40 trim length", "  a  ".trim().length, 1);
chk("A41 substring length", mixed.substring(0, 3).length, 3);
chk("A42 substr length", mixed.substr(0, 3).length, 3);
chk("A43 String() length", String(12345).length, 5);

// ---------------------------------------------------------------------------
// B. `charCodeAt` answers a code *unit* (never a code point).
// ---------------------------------------------------------------------------

chk("B01 ccA0", mixed.charCodeAt(0), 65);
chk("B02 ccA1 hi", mixed.charCodeAt(1), 0xD83D);
chk("B03 ccA2 lo", mixed.charCodeAt(2), 0xDE00);
chk("B04 ccA3", mixed.charCodeAt(3), 0xE9);
chk("B05 ccA4", mixed.charCodeAt(4), 0x4E2D);
chk("B06 ccA5 hi", mixed.charCodeAt(5), 0xD83D);
chk("B07 ccA6 lo", mixed.charCodeAt(6), 0xDE80);
chk("B08 ccA7", mixed.charCodeAt(7), 90);
chk("B09 cc astral0", astral.charCodeAt(0), 0xD83D);
chk("B10 cc astral1", astral.charCodeAt(1), 0xDE00);
chk("B11 cc lone_hi", lone_hi.charCodeAt(0), 0xD800);
chk("B12 cc lone_lo", lone_lo.charCodeAt(0), 0xDC00);
chk("B13 cc latin1", latin1.charCodeAt(1), 0xE9);
chk("B14 cc bmp", bmp.charCodeAt(0), 0x5143);
chk("B15 cc oob far", String(astral.charCodeAt(99)), "NaN");
chk("B16 cc oob neg", String(astral.charCodeAt(-1)), "NaN");
chk("B17 cc oob empty", String("".charCodeAt(0)), "NaN");
chk("B18 cc fractional truncates", mixed.charCodeAt(1.9), 0xD83D);
chk("B19 cc via param", code_at(mixed, 1), 0xD83D);
chk("B20 cc via param lo", code_at(mixed, 2), 0xDE00);
function code_at(s, i) { return s.charCodeAt(i); }
chk("B21 cc concat", ("😀" + "z").charCodeAt(2), 122);
chk("B22 cc concat hi", ("😀" + "z").charCodeAt(0), 0xD83D);

// ---------------------------------------------------------------------------
// C. `s[i]` / `charAt` / `at` / `codePointAt` answer one code unit at a time.
// ---------------------------------------------------------------------------

chk("C01 idx0", mixed[0], "A");
chk("C02 idx1 hi", mixed[1], "\uD83D");
chk("C03 idx2 lo", mixed[2], "\uDE00");
chk("C04 idx3", mixed[3], "é");
chk("C05 idx4", mixed[4], "中");
chk("C06 idx7", mixed[7], "Z");
chk("C07 idx oob", mixed[8], undefined);
chk("C08 idx far", mixed[999], undefined);
chk("C09 idx neg", mixed[-1], undefined);
chk("C10 typeof oob", typeof mixed[8], "undefined");
chk("C11 typeof in", typeof mixed[0], "string");
chk("C12 idx astral hi", astral[0], "\uD83D");
chk("C13 idx astral lo", astral[1], "\uDE00");
chk("C14 idx astral oob", astral[2], undefined);
chk("C15 idx lone_hi", lone_hi[0], "\uD800");
chk("C16 idx lone_lo", lone_lo[0], "\uDC00");
chk("C17 idx latin1", latin1[1], "é");
chk("C18 idx bmp", bmp[0], "元");
chk("C19 charAt astral0", astral.charAt(0), "\uD83D");
chk("C20 charAt astral1", astral.charAt(1), "\uDE00");
chk("C21 charAt oob", astral.charAt(2), "");
chk("C22 charAt neg", astral.charAt(-1), "");
chk("C23 at astral0", astral.at(0), "\uD83D");
chk("C24 at astral-1", astral.at(-1), "\uDE00");
chk("C25 at astral-2", astral.at(-2), "\uD83D");
chk("C26 at oob", astral.at(2), undefined);
chk("C27 at neg oob", astral.at(-3), undefined);
chk("C28 at latin1-1", latin1.at(-1), "o");
chk("C29 cp0 astral", astral.codePointAt(0), 0x1F600);
chk("C30 cp1 astral", astral.codePointAt(1), 0xDE00);
chk("C31 cp mixed1", mixed.codePointAt(1), 0x1F600);
chk("C32 cp mixed2", mixed.codePointAt(2), 0xDE00);
chk("C33 cp lone_hi", lone_hi.codePointAt(0), 0xD800);
chk("C34 cp lone_lo", lone_lo.codePointAt(0), 0xDC00);
chk("C35 cp oob", mixed.codePointAt(999), undefined);
chk("C36 cp neg", mixed.codePointAt(-1), undefined);
chk("C37 cp ascii", "A".codePointAt(0), 65);
chk("C38 idx via param", idx_of(mixed, 1), "\uD83D");
function idx_of(s, i) { return s[i]; }
chk("C39 idx concat", ("😀" + "z")[0], "\uD83D");
chk("C40 idx concat last", ("😀" + "z")[2], "z");
chk("C41 idx char eq", astral[0] === "\uD83D", true);
chk("C42 idx char ne", astral[0] === astral[1], false);

// ---------------------------------------------------------------------------
// D. Search / slice / split answer in code units too.
// ---------------------------------------------------------------------------

chk("D01 indexOf ascii", mixed.indexOf("Z"), 7);
chk("D02 indexOf lo", mixed.indexOf("\uDE00"), 2);
chk("D03 indexOf hi", mixed.indexOf("\uD83D"), 1);
chk("D04 indexOf missing", mixed.indexOf("q"), -1);
chk("D05 indexOf empty", "abc".indexOf(""), 0);
chk("D06 indexOf from", "abcabc".indexOf("a", 1), 3);
chk("D07 lastIndexOf", "abcabc".lastIndexOf("a"), 3);
chk("D08 lastIndexOf lo", mixed.lastIndexOf("\uDE80"), 6);
chk("D09 includes", mixed.includes("é中"), true);
chk("D10 includes astral", mixed.includes("🚀"), true);
chk("D11 includes no", mixed.includes("Q"), false);
chk("D12 startsWith", mixed.startsWith("A\uD83D"), true);
chk("D13 endsWith", mixed.endsWith("Z"), true);
chk("D14 slice", mixed.slice(1, 3), "\uD83D\uDE00");
chk("D15 slice neg", mixed.slice(-1), "Z");
chk("D16 slice astral", astral.slice(1), "\uDE00");
chk("D17 slice empty", "abc".slice(1, 1), "");
chk("D18 substring swap", "abcdef".substring(4, 1), "bcd");
chk("D19 substr neg", "abcdef".substr(-3), "def");
chk("D20 substr astral", astral.substr(1, 1), "\uDE00");
chk("D21 concat method", "a".concat("😀", "b").length, 4);
chk("D22 repeat astral", "😀".repeat(2), "😀😀");
chk("D23 padStart astral", "😀".padStart(4, "0"), "00😀");
chk("D24 padEnd astral", "😀".padEnd(4, "a"), "😀aa");
chk("D25 padStart no pad", "😀".padStart(1, "0"), "😀");
chk("D26 split astral", "a😀b".split("").join("|"), "a|\uD83D|\uDE00|b");
chk("D27 split sep", "a,b".split(",").length, 2);
chk("D28 split astral sep", "a😀b😀c".split("😀").join("-"), "a-b-c");
chk("D29 trim astral", " 😀 ".trim(), "😀");
chk("D30 replace astral", "a😀b".replace("😀", "X"), "aXb");
chk("D31 replaceAll astral", "a😀b😀".replaceAll("😀", "-"), "a-b-");
chk("D32 toUpperCase latin1", "é".toUpperCase(), "É");
chk("D33 toLowerCase", "ABC".toLowerCase(), "abc");
chk("D34 localeCompare eq", "a".localeCompare("a"), 0);
chk("D35 codePointAt after slice", astral.slice(0, 1).codePointAt(0), 0xD83D);
chk("D36 join astral", ["😀", "🚀"].join("").length, 4);
chk("D37 fromCharCode hi", String.fromCharCode(0xD83D).length, 1);
chk("D38 fromCharCode pair", (String.fromCharCode(0xD83D) + String.fromCharCode(0xDE00)).length, 2);
chk("D39 fromCodePoint", String.fromCodePoint(0x1F600).length, 2);
chk("D40 fromCodePoint cc", String.fromCodePoint(0x1F600).charCodeAt(0), 0xD83D);

// ---------------------------------------------------------------------------
// E. The prototype is observable: a patched `String.prototype.charCodeAt` is
//    the program's, and `delete` removes it. No fast path may answer over it.
// ---------------------------------------------------------------------------

var saved = String.prototype.charCodeAt;
String.prototype.charCodeAt = function () { return 42; };
chk("E01 patched cc", "abc".charCodeAt(0), 42);
chk("E02 patched cc astral", astral.charCodeAt(0), 42);
chk("E03 patched cc via param", code_at(mixed, 1), 42);
String.prototype.charCodeAt = saved;
chk("E04 restored cc", "abc".charCodeAt(0), 97);
chk("E05 restored cc astral", astral.charCodeAt(0), 0xD83D);

var savedAt = String.prototype.at;
String.prototype.at = function (i) { return "patched" + i; };
chk("E06 patched at", "abc".at(1), "patched1");
String.prototype.at = savedAt;
chk("E07 restored at", "abc".at(1), "b");

delete String.prototype.charCodeAt;
var thrown = false;
try { "abc".charCodeAt(0); } catch (e) { thrown = e instanceof TypeError; }
chk("E08 deleted cc throws", thrown, true);
chk("E09 deleted cc gone", typeof String.prototype.charCodeAt, "undefined");
String.prototype.charCodeAt = saved;
chk("E10 reinstalled cc", "abc".charCodeAt(1), 98);

// `.length` is an own, non-writable, non-configurable property of the wrapper,
// so a program cannot shadow it: the read is the string's own count.
var desc = Object.getOwnPropertyDescriptor("abc", "length");
chk("E11 length not writable", desc.writable, false);
chk("E12 length not configurable", desc.configurable, false);
chk("E13 length not enumerable", desc.enumerable, false);
chk("E14 length value", desc.value, 3);
chk("E15 astral length desc", Object.getOwnPropertyDescriptor(astral, "length").value, 2);

// ---------------------------------------------------------------------------
// F. Ordering and equality are by code unit, not by UTF-8 byte.
// ---------------------------------------------------------------------------

chk("F01 lt", "abc" < "abd", true);
chk("F02 eq", "abc" === "abc", true);
chk("F03 ne", "abc" === "abd", false);
chk("F04 astral eq", "😀" === "😀", true);
chk("F05 astral ne", "😀" === "🚀", false);
chk("F06 latin1 eq", "é" === "\u00e9", true);
chk("F07 lt latin1", "a" < "é", true);
chk("F08 lone surrogates differ", "\uD800" === "\uDC00", false);
chk("F09 surrogate lt bmp", "\uD800" < "\uFFFF", true);
chk("F10 astral lt bmp", "😀" < "\uFFFF", true);
chk("F11 surrogate vs latin1", "\uD800" > "z", true);

// ---------------------------------------------------------------------------
// G. The six wrong answers this file exists for, stated one by one.
// ---------------------------------------------------------------------------

chk("G01 param astral len", (function (s) { return s.length; })("a😀b"), 4);
chk("G02 concat latin1 len", ("é" + "z").length, 2);
chk("G03 concat bmp len", ("元" + "z").length, 2);
chk("G04 astral idx len", astral[0].length, 1);
chk("G05 latin1 idx len", "é"[0].length, 1);
chk("G06 astral idx3", "a😀b"[3], "b");
chk("G07 astral idx1", "a😀b"[1], "\uD83D");
chk("G08 astral idx2", "a😀b"[2], "\uDE00");
chk("G09 astral idx oob", "a😀b"[4], undefined);
chk("G10 via helper", helper_len("a😀b"), 4);
function helper_len(s) { return s.length + 0; }

// -0 must stay -0 through the check helper (chk compares with Object.is-like
// semantics on zero), and -0 is falsy, so `x.length ? … : …` takes the else arm.
chk("G11 neg zero", 1 / -0, -Infinity);

print("UNICODE_OK " + count + (fails === 0 ? "" : (" FAILS " + fails)));
