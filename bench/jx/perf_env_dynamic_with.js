let total = 0;
let x = 8;
for (let i = 0; i < 500; i++) {
 let scope = { x: i };
 with (scope) { total += x; }
}
print(total + x);
