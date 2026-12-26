// `.length` of a text known at compile time is a **UTF-16 code-unit count**,
// and it needs no string *value* — so it stays exact and stays on the compiled
// tier even when the text is not ASCII.
//
// This file is the compiled-tier half of `string_unicode_code_units.js`: the
// native string representation is NUL-terminated bytes (and `ConstString`
// embeds UTF-8), so a non-ASCII text may not become a native *value* — but a
// fold that never materialises one is answered from the source text and is
// exact (`encode_utf16().count()`).
//
// It must run on the `compiled` tier, and it must print exactly what node
// prints. If a later change makes the native length a byte count, this file
// answers 6/3/4 where node answers 4/2/2; if a later change declines the whole
// unit instead of folding, the tier drops to tier1/vm — both are visible:
//
//     JX_TRACE_TIER=1 jx string_unicode_static_folds.js   # want: JX-TIER-ENTER: compiled
//     node string_unicode_static_folds.js                 # (with globalThis.print = console.log)

var fails = 0;
var count = 0;
// The failure path prints the *label* only: concatenating an untyped parameter
// into a string is itself a construct the native lowering refuses, and this
// file must run on the compiled tier.
function chk(label, actual, expected) {
  count++;
  if (actual !== expected) {
    fails++;
    print("FAIL " + label);
  }
}

// ASCII: one byte, one code unit, one code point — every model agrees.
chk("S01 ascii", "abc".length, 3);
chk("S02 empty", "".length, 0);
chk("S03 ascii long", "abcdefghijklmnopqrstuvwxyz".length, 26);

// Latin-1: one code unit, two UTF-8 bytes. The byte count is the wrong answer.
chk("S04 latin1", "héllo".length, 5);
chk("S05 latin1 only", "é".length, 1);
chk("S06 latin1 pair", "éé".length, 2);
chk("S07 latin1 upper", "É".length, 1);
chk("S08 latin1 sharp s", "ß".length, 1);

// BMP outside Latin-1: one code unit, three UTF-8 bytes.
chk("S09 cjk", "元".length, 1);
chk("S10 cjk pair", "元美".length, 2);
chk("S11 greek", "Ω".length, 1);
chk("S12 em dash", "—".length, 1);

// Astral: one code point, two code units, four UTF-8 bytes. The code-unit
// count is the answer, so the emoji counts as 2.
chk("S13 astral", "😀".length, 2);
chk("S14 astral pair", "😀😀".length, 4);
chk("S15 astral in ascii", "a😀b".length, 4);
chk("S16 rocket", "🚀".length, 2);
chk("S17 mixed", "A😀é中🚀Z".length, 8);
chk("S18 mixed2", "é中😀".length, 4);

// The same fold through a binding whose text is known. An *ASCII* binding keeps
// its value in a native register, so it stays compiled; a non-ASCII binding
// cannot (its declaration would have to store the text — see
// `emit_str_value`), which is why the non-ASCII rows above are folds and not
// variables.
var a = "abc";
chk("S19 binding", a.length, 3);
chk("S20 binding bracketed", a["length"], 3);
chk("S21 empty binding", "".length, 0);

// A count is an integer, so it participates in arithmetic like any other.
chk("S24 arithmetic", "😀".length * 3, 6);
chk("S25 compare", "😀".length === 2 ? 1 : 0, 1);
chk("S26 sum", "é".length + "元".length + "😀".length, 4);
chk("S27 bracketed astral", "a😀b"["length"], 4);
chk("S28 bracketed latin1", "héllo"["length"], 5);

print("STATIC_FOLDS_OK " + count + (fails === 0 ? "" : (" FAILS " + fails)));
