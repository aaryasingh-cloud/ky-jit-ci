// String property reads on the *native* lane — a print-for-print differential
// against node.
//
// Every line is a value the native tier must answer by itself: `print` of the
// read, so the *printed bytes* are the assertion. Run it under node and under
// jx and diff the two outputs; one wrong answer changes a line.
//
// Why print instead of comparing inside the program: the comparison itself is
// exact even when the *value* is mis-typed (`jx_str_eq` compares the bytes), so
// an in-program `eq` would hide a mis-typed value — and a mis-typed character
// is exactly the bug this file exists for: `print(s["1"])` for `"hello"`
// answered the 1-char string's pointer as the integer `136269810278470` where
// node answers `e`, because the lowering folded the key onto the element read
// while `type_of` still said `JxValue`.
//
// Latin-1 only, and only the two forms a string answers by itself: `length`
// (which the runtime `strlen` helper answers for any string-typed receiver) and
// an index read on a text known at compile time. An index read on a receiver
// whose *length* is not known needs a runtime bound proof and stays on the VM
// tier; UTF-16 / astral / wrapper / Proxy / method cases live in
// `string_prop_read_intrinsic.js`, which is a VM-tier differential by
// construction (a UTF-16 literal declines native lowering before entry).

var s = "hello";
var empty = "";
var abc = "abcdef";

// `.length`, every spelling — on a static text the count folds, and a spellings
// change must not change the answer.
print(s.length);
print(empty.length);
print(abc.length);
print(s["length"]);
print(abc["length"]);
print("hello".length);
print('world'.length);
print("a b".length);
print(("a" + "bc").length);
print(s.length === s["length"]);

// An index read at a compile-time index on a text known at compile time.
print(s[0]);
print(s[1]);
print(s[4]);
print(s["0"]);
print(s["1"]);
print(s["4"]);
print(abc[5]);
print("xyz"[2]);
print(s[1] === s["1"]);

// Past the end and negative are `undefined` in every JS engine — never the
// string's header word.
print(s[5]);
print(s[99]);
print(s[-1]);
print(s["5"]);
print(s["99"]);
print(empty[0]);
print(typeof s[1]);
print(typeof s[99]);

// A character is a string, one code unit long, and it concatenates as one. The
// *equality* matters as much as the print: `===` picks its comparison from the
// static type, so a character typed `JxValue` was compared as an integer word
// and answered `false` for `s["3"] === "l"` where node answers `true`.
print(s[3] === "l");
print(s["3"] === "l");
print(s["1"] === "e");
print(s[1] === s[3]);
print(s[1].length);
print(s[1] === "e");
print(s[1] + "!");
print("" + s[0] + s[4]);
print(loc_len() * 2);

// `.length` on every string-typed receiver shape: a field, a parameter, a call
// result, a local, and a concatenation (each answered by the `strlen` helper).
function fieldlen(o) { return o.name.length; }
function paramlen(p) { return p.length; }
function retstr() { return "abcdef"; }
function loc_len() { return "abcdef".length; }
print(fieldlen({ name: "hello" }));
print(paramlen("hello"));
print(paramlen(""));
print(retstr().length);
var loc = "abcdef";
print(loc.length);
var cat = "ab" + loc;
print(cat.length);
