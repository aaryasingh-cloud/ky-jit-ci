let top = { value: 7 };
let a = Object.create(top);
let b = Object.create(a);
let c = Object.create(b);
let d = Object.create(c);
let sum = 0;
for (let i=0;i<50000;i++) {
    sum += d.value;
}
print(sum);
