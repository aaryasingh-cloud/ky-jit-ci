function yes(v){if(!v)throw Error("expected true");}
function no(v){if(v)throw Error("expected false");}
yes(/(?i:\w)/u.test("ſ"));no(/(?i:\W)/u.test("ſ"));
yes(/(?i:\b)ſ/u.test("ſ"));yes(/Z(?i:\B)ſ/u.test("Zſ"));
yes(/(?i:\p{Lu})/u.test("a"));yes(/(?i:\P{Lu})/u.test("A"));
yes(/ϑ/iu.test("ϴ"));no(/s/i.test("ſ"));yes(/s/iu.test("ſ"));
no(/i/iu.test("ı"));no(/i/i.test("ı"));
yes(new RegExp("\\cА").test("\\cА"));no(new RegExp("\\cА").test(String.fromCharCode(0x410%32)));
yes(new RegExp("[\\c]").test("\\"));yes(new RegExp("[\\c]").test("c"));
yes(new RegExp("[\\c0]").test(String.fromCharCode(16)));
print("REFERENCE_REGEXP_CANONICAL_CASE_OK");
