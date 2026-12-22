// JX-IR benchmark suite — N-body simulation
//
// Kernel class: float-heavy, struct-of-douples field access.
// AGENTS.md §10: "nbody (float-heavy)".
// CI gate P1: nbody/spectral <= 1.15x gcc -O2.
//
// Standard 5-body solar system (Sun + Jupiter, Saturn, Uranus, Neptune) with
// the classic CLBG initial conditions. Advances the system by a fixed number
// of steps and reports the total energy before and after.
//
// Deterministic: fixed initial state, fixed step count, fixed dt.
//
// The C equivalent (bench/c/nbody.c) performs the identical arithmetic in the
// identical order, so the energy bit patterns must match exactly. The checksum
// is therefore emitted as the raw IEEE-754 bit pattern (hex), not as a decimal
// string, so that any last-bit difference is visible.

// ---------------------------------------------------------------------------
// Portable helpers (self-contained: no imports, no modules).
// ---------------------------------------------------------------------------

var OUT = (typeof print === "function")
  ? print
  : function (s) { console.log(s); };

var NOW = (typeof performance !== "undefined" && performance.now)
  ? function () { return performance.now(); }
  : function () { return Date.now(); };

// Reinterpret a double as its IEEE-754 bit pattern, rendered as 16 lowercase
// hex digits. Bit-exact across engines, unlike Number->string conversions.
var __f64 = new Float64Array(1);
var __u32 = new Uint32Array(__f64.buffer);
function f64bits(x) {
  __f64[0] = x;
  var hi = __u32[1];
  var lo = __u32[0];
  var a = "00000000" + hi.toString(16);
  var b = "00000000" + lo.toString(16);
  return "0x" + a.slice(-8) + b.slice(-8);
}

// ---------------------------------------------------------------------------
// Kernel parameters. MUST stay identical to bench/c/nbody.c.
// ---------------------------------------------------------------------------

var SOLAR_MASS = 4 * Math.PI * Math.PI;
var DAYS_PER_YEAR = 365.24;
var STEPS = 3000000;
var DT = 0.01;

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

function Body(x, y, z, vx, vy, vz, mass) {
  this.x = x; this.y = y; this.z = z;
  this.vx = vx; this.vy = vy; this.vz = vz;
  this.mass = mass;
}

var bodies = [
  // Sun
  new Body(0, 0, 0, 0, 0, 0, SOLAR_MASS),
  // Jupiter
  new Body(
    4.84143144246472090e+00,
    -1.16032004402742839e+00,
    -1.03622044471123109e-01,
    1.66407656207436682e-03 * DAYS_PER_YEAR,
    7.69901118419740425e-03 * DAYS_PER_YEAR,
    -6.90460016972063023e-05 * DAYS_PER_YEAR,
    9.54791938424326609e-04 * SOLAR_MASS),
  // Saturn
  new Body(
    8.34336671824457987e+00,
    4.12479856412430479e+00,
    -4.03523417114321381e-01,
    -2.76742510726852011e-03 * DAYS_PER_YEAR,
    4.99852801234917238e-03 * DAYS_PER_YEAR,
    2.30417297573763929e-05 * DAYS_PER_YEAR,
    2.85885980666130812e-04 * SOLAR_MASS),
  // Uranus
  new Body(
    1.28943695621391310e+01,
    -1.51111514016986312e+01,
    -2.23307578892655734e-01,
    2.96460137564761618e-03 * DAYS_PER_YEAR,
    2.37847173959780950e-03 * DAYS_PER_YEAR,
    -2.96589568540272156e-05 * DAYS_PER_YEAR,
    4.36624404335156298e-05 * SOLAR_MASS),
  // Neptune
  new Body(
    1.53796971148509165e+01,
    -2.59193146099879641e+01,
    1.79258772950390681e-01,
    2.68067772490389322e-03 * DAYS_PER_YEAR,
    1.62824170038242295e-03 * DAYS_PER_YEAR,
    -9.51592254519715870e-05 * DAYS_PER_YEAR,
    5.15138902046611651e-05 * SOLAR_MASS)
];

// Pairwise gravitational impulse + position update.
function advance(dt) {
  var n = bodies.length;
  var i, j;

  for (i = 0; i < n; i++) {
    var bi = bodies[i];
    for (j = i + 1; j < n; j++) {
      var bj = bodies[j];
      var dx = bi.x - bj.x;
      var dy = bi.y - bj.y;
      var dz = bi.z - bj.z;
      var distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
      var mag = dt / (distance * distance * distance);
      bi.vx = bi.vx - dx * bj.mass * mag;
      bi.vy = bi.vy - dy * bj.mass * mag;
      bi.vz = bi.vz - dz * bj.mass * mag;
      bj.vx = bj.vx + dx * bi.mass * mag;
      bj.vy = bj.vy + dy * bi.mass * mag;
      bj.vz = bj.vz + dz * bi.mass * mag;
    }
  }

  for (i = 0; i < n; i++) {
    var b = bodies[i];
    b.x = b.x + dt * b.vx;
    b.y = b.y + dt * b.vy;
    b.z = b.z + dt * b.vz;
  }
}

// Total system energy: kinetic + pairwise gravitational potential.
function energy() {
  var n = bodies.length;
  var e = 0.0;
  var i, j;

  for (i = 0; i < n; i++) {
    var b = bodies[i];
    e = e + 0.5 * b.mass * (b.vx * b.vx + b.vy * b.vy + b.vz * b.vz);
  }

  for (i = 0; i < n; i++) {
    var bi = bodies[i];
    for (j = i + 1; j < n; j++) {
      var bj = bodies[j];
      var dx = bi.x - bj.x;
      var dy = bi.y - bj.y;
      var dz = bi.z - bj.z;
      var distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
      e = e - (bi.mass * bj.mass) / distance;
    }
  }

  return e;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function main() {
  var e0 = energy();
  var i;
  for (i = 0; i < STEPS; i++) {
    advance(DT);
  }
  var e1 = energy();

  OUT("nbody: bodies=" + bodies.length + " steps=" + STEPS + " dt=" + DT);
  OUT("  energy before = " + e0.toFixed(9));
  OUT("  energy after  = " + e1.toFixed(9));
  OUT("  delta         = " + (e1 - e0).toFixed(9));

  // Checksum = bit pattern of the final energy.
  return f64bits(e1);
}

var __t0 = NOW();
var __result = main();
var __t1 = NOW();

OUT("BENCH nbody checksum=" + __result);
OUT("BENCH nbody time_ms=" + (__t1 - __t0));
