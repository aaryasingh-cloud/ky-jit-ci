// Mandelbrot iteration-sum over a fixed 8x8 grid. JX-IR-compatible subset.
// Faithful port of bench/mandelbrot.js: identical arithmetic in the identical
// order, so the accumulated iteration count matches the V8/gcc checksum
// (97350000 = 6000 repeats x 16225 per frame).
let W = 8;
let H = 8;
let MAX_ITER = 1000;
let REPEAT = 6000;
let X0 = -2.0;
let X1 = 0.5;
let Y0 = -1.25;
let Y1 = 1.25;
let checksum = 0;
let r = 0;
while (r < REPEAT) {
  let j = 0;
  while (j < H) {
    let ci = Y0 + (j * (Y1 - Y0)) / H;
    let i = 0;
    while (i < W) {
      let cr = X0 + (i * (X1 - X0)) / W;
      let zr = 0.0;
      let zi = 0.0;
      let k = 0;
      while (k < MAX_ITER && (zr * zr + zi * zi) <= 4.0) {
        let tr = zr * zr - zi * zi + cr;
        zi = 2.0 * zr * zi + ci;
        zr = tr;
        k = k + 1;
      }
      checksum = checksum + k;
      i = i + 1;
    }
    j = j + 1;
  }
  r = r + 1;
}
print(checksum);
