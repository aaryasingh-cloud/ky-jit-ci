// Fannkuch-redux style permutation flip count. JX-IR-compatible subset.
let N = 8;
let count = [0,0,0,0,0,0,0,0,0];
let perm = [0,0,0,0,0,0,0,0,0];
let maxflips = 0;
let checksum = 0;
let i = 0;
while (i < N) { count[i] = i; perm[i] = i; i = i + 1; }
let permcount = 1;
while (permcount <= 40320) {
  let flips = 0;
  let p0 = perm[0];
  if (p0 > 0) {
    let p = [0,0,0,0,0,0,0,0,0];
    let j = 0;
    while (j < N) { p[j] = perm[j]; j = j + 1; }
    while (p[0] > 0) {
      let n = p[0];
      let a = 0;
      let b = n;
      while (a < b) {
        let t = p[a]; p[a] = p[b]; p[b] = t;
        a = a + 1; b = b - 1;
      }
      flips = flips + 1;
    }
  }
  if (flips > maxflips) { maxflips = flips; }
  if (permcount % 2 == 0) { checksum = checksum + flips; }
  else { checksum = checksum - flips; }
  // next permutation (odometer)
  let k = N - 1;
  while (k > 0 && count[k] >= k) { count[k] = 0; k = k - 1; }
  count[k] = count[k] + 1;
  let first = perm[0];
  let m = 0;
  while (m < k) { perm[m] = perm[m + 1]; m = m + 1; }
  perm[k] = first;
  permcount = permcount + 1;
}
print(checksum);
