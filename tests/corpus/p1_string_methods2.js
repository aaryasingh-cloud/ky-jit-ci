// P1: 12 string methods - more cases
let s = "  Hello World  ";
print(s.trim());
print(s.trimStart());
print(s.trimEnd());
print(s.padStart(20, "*"));
print(s.padEnd(20, "*"));
print(s.repeat(3));
print(s.startsWith("Hello"));
print(s.endsWith("World"));
print(s.includes("World"));
print(s.codePointAt(0));
print(String.fromCodePoint(72));
print(s.normalize());