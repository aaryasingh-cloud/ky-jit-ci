// Class-heavy: many instances, methods, getters, super, private fields.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
class Shape {
  constructor(x, y) { this.x = x; this.y = y; this.tag = "s"; }
  get area() { return this.x * this.y; }
  get name() { return "shape"; }
  scale(k) { return this.x * k + this.y * k; }
}
class Rect extends Shape {
  #hidden = 3;
  constructor(x, y) { super(x, y); this.tag = "r"; }
  get area() { return super.area + this.#hidden; }
  get name() { return "rect:" + super.name; }
  scale(k) { return super.scale(k) + this.#hidden * k; }
}
var N = 300, M = 1800;
var acc = 0;
var keep = [];
for (var n = 0; n < N; n++) { keep.push(new Rect(n % 17 + 1, n % 13 + 1)); }
for (var m = 0; m < M; m++) {
  var o = keep[m % N];
  acc = (acc + o.area + o.scale(2) + o.name.length + o.tag.length) % 1000003;
}
out(acc);
