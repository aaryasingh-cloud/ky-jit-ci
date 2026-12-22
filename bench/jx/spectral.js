// Spectral norm (power method), integer-scaled. JX-IR-compatible subset.
let N = 50;
let u = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0];
let v = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0];
let iters = 100;
let it = 0;
while (it < iters) {
  let i = 0;
  while (i < N) {
    let sum = 0;
    let j = 0;
    while (j < N) {
      let a = i + j;
      let b = i - j;
      if (b < 0) { b = -b; }
      sum = sum + (1000000 / (a * a + b * b + 1)) * u[j];
      j = j + 1;
    }
    v[i] = sum / 1000;
    i = i + 1;
  }
  let i2 = 0;
  while (i2 < N) {
    let sum2 = 0;
    let j2 = 0;
    while (j2 < N) {
      let a = i2 + j2;
      let b = i2 - j2;
      if (b < 0) { b = -b; }
      sum2 = sum2 + (1000000 / (a * a + b * b + 1)) * v[j2];
      j2 = j2 + 1;
    }
    u[i2] = sum2 / 1000;
    i2 = i2 + 1;
  }
  it = it + 1;
}
let total = 0;
let t = 0;
while (t < N) { total = total + u[t]; t = t + 1; }
print(total);
