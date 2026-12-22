// N-body, integer-scaled (x1000) fixed-point. JX-IR-compatible subset.
let N = 5;
let px = [0, 1000, -2000, 3000, -4000];
let py = [0, 2000, -3000, 4000, -5000];
let pz = [0, 3000, -4000, 5000, -6000];
let vx = [0, 0, 0, 0, 0];
let vy = [0, 0, 0, 0, 0];
let vz = [0, 0, 0, 0, 0];
let mass = [1000, 2000, 3000, 4000, 5000];
let steps = 2000;
let s = 0;
while (s < steps) {
  let i = 0;
  while (i < N) {
    let j = 0;
    while (j < N) {
      if (i != j) {
        let dx = px[j] - px[i];
        let dy = py[j] - py[i];
        let dz = pz[j] - pz[i];
        let d2 = (((dx * dx + dy * dy + dz * dz) / 1000) | 0) + 1;
        let mag = ((mass[i] * mass[j]) / d2) | 0;
        vx[i] = vx[i] + (((dx * mag) / 1000000) | 0);
        vy[i] = vy[i] + (((dy * mag) / 1000000) | 0);
        vz[i] = vz[i] + (((dz * mag) / 1000000) | 0);
      }
      j = j + 1;
    }
    i = i + 1;
  }
  let k = 0;
  while (k < N) {
    px[k] = px[k] + ((vx[k] / 1000) | 0);
    py[k] = py[k] + ((vy[k] / 1000) | 0);
    pz[k] = pz[k] + ((vz[k] / 1000) | 0);
    k = k + 1;
  }
  s = s + 1;
}
let sum = 0;
let t = 0;
while (t < N) { sum = sum + px[t] + py[t] + pz[t]; t = t + 1; }
print(sum);
