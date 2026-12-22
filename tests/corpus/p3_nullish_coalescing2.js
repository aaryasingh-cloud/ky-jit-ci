// P3: ?? (nullish coalescing) - more cases
let a = 0;
let b = a ?? 42;
print(b); // 0 (not nullish)
let c = "";
let d = c ?? "default";
print(d); // "" (not nullish)
let e = false;
let f = e ?? true;
print(f); // false (not nullish)