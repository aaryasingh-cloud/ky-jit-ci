// JX-IR benchmark suite — DeltaBlue constraint solver
//
// Kernel class: object-heavy, polymorphic method dispatch, incremental
// graph re-planning.
// AGENTS.md §10: "delta-blue (object-heavy, polymorphic)".
// CI gate P2: delta-blue <= 1.4x gcc -O2.
//
// A DeltaBlue-style incremental constraint solver. Constraints form a graph
// over variables; the planner decides which constraint determines each
// variable, propagates values, and incrementally re-plans when a stronger
// constraint overrides a weaker one. Dispatch through the Constraint
// interface is deliberately polymorphic (5 concrete constraint classes).
//
// Deterministic: fixed graph shapes, fixed edit sequence, no randomness.
//
// No C equivalent: this kernel measures object allocation, shape-guarded
// property access and polymorphic call dispatch, which are JX-IR tiering
// concerns rather than gcc -O2 codegen concerns.

// ---------------------------------------------------------------------------
// Portable helpers (self-contained: no imports, no modules).
// ---------------------------------------------------------------------------

var OUT = (typeof print === "function")
  ? print
  : function (s) { console.log(s); };

var NOW = (typeof performance !== "undefined" && performance.now)
  ? function () { return performance.now(); }
  : function () { return Date.now(); };

// ---------------------------------------------------------------------------
// Strength
//
// Higher arithmeticValue = stronger. `required` is the strongest user
// strength; `absoluteWeakest` is the floor used to initialise walkStrength.
// ---------------------------------------------------------------------------

function Strength(arithmeticValue, symbolicName) {
  this.arithmeticValue = arithmeticValue;
  this.symbolicName = symbolicName;
}

Strength.prototype.sameAs = function (other) {
  return this.arithmeticValue === other.arithmeticValue;
};
Strength.prototype.stronger = function (other) {
  return this.arithmeticValue > other.arithmeticValue;
};
Strength.prototype.weaker = function (other) {
  return this.arithmeticValue < other.arithmeticValue;
};
Strength.prototype.strongest = function (other) {
  return this.stronger(other) ? this : other;
};
Strength.prototype.weakest = function (other) {
  return this.weaker(other) ? this : other;
};

Strength.REQUIRED = new Strength(1000, "required");
Strength.STRONG_PREFERRED = new Strength(800, "strongPreferred");
Strength.STRONG_DEFAULT = new Strength(600, "strongDefault");
Strength.PREFERRED = new Strength(400, "preferred");
Strength.DEFAULT = new Strength(200, "default");
Strength.WEAK_DEFAULT = new Strength(100, "weakDefault");
Strength.WEAKEST = new Strength(0, "weakest");
Strength.ABSOLUTE_WEAKEST = new Strength(-1, "absoluteWeakest");

// ---------------------------------------------------------------------------
// Variable
// ---------------------------------------------------------------------------

function Variable(name) {
  this.name = name;
  this.value = 0;
  this.constraints = [];
  this.determinedBy = null;
  this.walkStrength = Strength.ABSOLUTE_WEAKEST;
  this.mark = 0;
}

Variable.prototype.addConstraint = function (c) {
  this.constraints.push(c);
};

Variable.prototype.removeConstraint = function (c) {
  var cs = this.constraints;
  var i;
  for (i = 0; i < cs.length; i++) {
    if (cs[i] === c) {
      cs.splice(i, 1);
      return;
    }
  }
};

// ---------------------------------------------------------------------------
// Constraint hierarchy
// ---------------------------------------------------------------------------

var FORWARD = 1;   // v1 -> v2
var BACKWARD = 2;  // v2 -> v1

function Constraint(strength) {
  this.strength = strength;
  this.mark = 0;
}

// `satisfied` means "this constraint is already the determiner of its output
// in the current plan" — NOT "the values happen to agree". That distinction
// matters: two variables that coincidentally hold equal values still need the
// equality constraint registered so it can propagate later edits.
Constraint.prototype.addToGraph = function () {};
Constraint.prototype.removeFromGraph = function () {};
Constraint.prototype.chooseMethod = function (mark) { return null; };
Constraint.prototype.isInput = function () { return false; };
Constraint.prototype.execute = function () {};
Constraint.prototype.satisfied = function () { return false; };
Constraint.prototype.output = function () { return null; };

// --- UnaryConstraint: a single variable, no inputs. ------------------------

function UnaryConstraint(v, strength) {
  Constraint.call(this, strength);
  this.v = v;
}

UnaryConstraint.prototype = Object.create(Constraint.prototype);
UnaryConstraint.prototype.constructor = UnaryConstraint;

UnaryConstraint.prototype.addToGraph = function () {
  this.v.addConstraint(this);
};
UnaryConstraint.prototype.removeFromGraph = function () {
  this.v.removeConstraint(this);
};
UnaryConstraint.prototype.isInput = function () { return true; };
UnaryConstraint.prototype.output = function () { return this.v; };
UnaryConstraint.prototype.satisfied = function () {
  return this.v.determinedBy === this;
};
UnaryConstraint.prototype.execute = function () {};

// --- StayConstraint: holds a variable at its current value. ----------------

function StayConstraint(v, strength) {
  UnaryConstraint.call(this, v, strength);
}
StayConstraint.prototype = Object.create(UnaryConstraint.prototype);
StayConstraint.prototype.constructor = StayConstraint;

// --- EditConstraint: an externally suggested value. ------------------------

function EditConstraint(v, strength) {
  UnaryConstraint.call(this, v, strength);
  // Start from the variable's current value so the first add is a no-op
  // rather than clobbering the variable with null.
  this.suggested = v.value;
}
EditConstraint.prototype = Object.create(UnaryConstraint.prototype);
EditConstraint.prototype.constructor = EditConstraint;

EditConstraint.prototype.satisfied = function () {
  return this.v.determinedBy === this && this.v.value === this.suggested;
};
EditConstraint.prototype.execute = function () {
  this.v.value = this.suggested;
};

// --- BinaryConstraint: relates two variables. ------------------------------

function BinaryConstraint(v1, v2, strength) {
  Constraint.call(this, strength);
  this.v1 = v1;
  this.v2 = v2;
  this.direction = FORWARD;
}

BinaryConstraint.prototype = Object.create(Constraint.prototype);
BinaryConstraint.prototype.constructor = BinaryConstraint;

BinaryConstraint.prototype.addToGraph = function () {
  this.v1.addConstraint(this);
  this.v2.addConstraint(this);
  this.direction = FORWARD;
};
BinaryConstraint.prototype.removeFromGraph = function () {
  this.v1.removeConstraint(this);
  this.v2.removeConstraint(this);
};
BinaryConstraint.prototype.output = function () {
  return (this.direction === FORWARD) ? this.v2 : this.v1;
};
BinaryConstraint.prototype.inputVar = function () {
  return (this.direction === FORWARD) ? this.v1 : this.v2;
};

// If the current output is already determined but the other variable is free,
// flip the direction so this constraint can still determine something.
BinaryConstraint.prototype.chooseMethod = function (mark) {
  var out = this.output();
  var other = (out === this.v1) ? this.v2 : this.v1;
  if (out.determinedBy != null && other.determinedBy == null) {
    this.direction = (this.direction === FORWARD) ? BACKWARD : FORWARD;
    return this;
  }
  return null;
};

// --- EqualityConstraint: v1 == v2 ------------------------------------------

function EqualityConstraint(v1, v2, strength) {
  BinaryConstraint.call(this, v1, v2, strength);
}
EqualityConstraint.prototype = Object.create(BinaryConstraint.prototype);
EqualityConstraint.prototype.constructor = EqualityConstraint;

EqualityConstraint.prototype.execute = function () {
  var out = this.output();
  var in_ = this.inputVar();
  out.value = in_.value;
};
EqualityConstraint.prototype.satisfied = function () {
  return this.output().determinedBy === this;
};

// --- ScaleConstraint: dest = scale * src + offset --------------------------

function ScaleConstraint(src, scale, offset, dest, strength) {
  BinaryConstraint.call(this, src, dest, strength);
  this.scale = scale;
  this.offset = offset;
}
ScaleConstraint.prototype = Object.create(BinaryConstraint.prototype);
ScaleConstraint.prototype.constructor = ScaleConstraint;

ScaleConstraint.prototype.execute = function () {
  var out = this.output();
  var in_ = this.inputVar();
  if (out === this.v2) {
    out.value = this.scale * in_.value + this.offset;
  } else {
    out.value = (in_.value - this.offset) / this.scale;
  }
};
ScaleConstraint.prototype.satisfied = function () {
  return this.output().determinedBy === this;
};

// --- OffsetConstraint: dest = src + offset ---------------------------------

function OffsetConstraint(src, offset, dest, strength) {
  BinaryConstraint.call(this, src, dest, strength);
  this.offset = offset;
}
OffsetConstraint.prototype = Object.create(BinaryConstraint.prototype);
OffsetConstraint.prototype.constructor = OffsetConstraint;

OffsetConstraint.prototype.execute = function () {
  var out = this.output();
  var in_ = this.inputVar();
  if (out === this.v2) {
    out.value = in_.value + this.offset;
  } else {
    out.value = in_.value - this.offset;
  }
};
OffsetConstraint.prototype.satisfied = function () {
  return this.output().determinedBy === this;
};

// ---------------------------------------------------------------------------
// Planner
// ---------------------------------------------------------------------------

function Planner() {
  this.currentMark = 0;
  this.addCount = 0;
  this.removeCount = 0;
  this.executeCount = 0;
}

// Add a constraint; if it overrides a weaker determiner, remove that one.
Planner.prototype.addConstraint = function (c) {
  var overridden = this.incrementalAdd(c);
  this.addCount = this.addCount + 1;
  if (overridden != null) {
    this.incrementalRemove(overridden);
  }
};

Planner.prototype.incrementalAdd = function (c) {
  var overridden = null;
  if (c.satisfied()) {
    return overridden;
  }
  this.currentMark = this.currentMark + 1;
  c.addToGraph();
  var v = c.output();
  if (v.determinedBy != null) {
    overridden = this.satisfy(v, c);
  } else {
    this.addPropagate(c);
  }
  return overridden;
};

Planner.prototype.incrementalRemove = function (c) {
  var v = c.output();
  c.removeFromGraph();
  this.removeCount = this.removeCount + 1;
  if (v.determinedBy === c) {
    v.determinedBy = null;
    v.walkStrength = Strength.ABSOLUTE_WEAKEST;
    this.unwindPropagate(v);
  }
};

// v is already determined; c also wants to determine it.
Planner.prototype.satisfy = function (v, c) {
  if (c.mark === this.currentMark) {
    return null;
  }
  c.mark = this.currentMark;

  // Try to redirect c to a different output variable first.
  var redirected = c.chooseMethod(this.currentMark);
  if (redirected != null) {
    return redirected;
  }

  var d = v.determinedBy;
  if (d == null) {
    this.determine(v, c);
    return null;
  }
  if (c.strength.stronger(d.strength)) {
    this.determine(v, c);
    return d;
  }
  return null;
};

Planner.prototype.determine = function (v, c) {
  v.determinedBy = c;
  v.walkStrength = c.strength;
  this.executeCount = this.executeCount + 1;
  c.execute();
};

// c's output is undetermined: determine it, then propagate downstream.
Planner.prototype.addPropagate = function (c) {
  var v = c.output();
  c.mark = this.currentMark;
  this.determine(v, c);
  this.propagateFrom(v);
};

// Re-derive every value downstream of v. Only recurses when a value actually
// changes, so re-propagating an already-consistent subgraph is cheap.
Planner.prototype.propagateFrom = function (v) {
  var cs = v.constraints;
  var i;
  for (i = 0; i < cs.length; i++) {
    var c = cs[i];
    if (c.mark === this.currentMark) {
      continue;
    }
    c.mark = this.currentMark;
    var out = c.output();
    if (out.determinedBy === c) {
      var old = out.value;
      this.executeCount = this.executeCount + 1;
      c.execute();
      if (out.value !== old) {
        this.propagateFrom(out);
      }
    } else if (out.determinedBy == null) {
      this.determine(out, c);
      this.propagateFrom(out);
    }
  }
};

// v lost its determiner: try to find a new one among its constraints.
Planner.prototype.unwindPropagate = function (v) {
  var cs = v.constraints;
  var best = null;
  var i;
  for (i = 0; i < cs.length; i++) {
    var c = cs[i];
    if (c.mark === this.currentMark) {
      continue;
    }
    c.mark = this.currentMark;
    if (c.output() !== v) {
      continue;
    }
    if (best == null || c.strength.stronger(best.strength)) {
      best = c;
    }
  }
  if (best != null) {
    this.determine(v, best);
    this.propagateFrom(v);
  }
};

// Re-suggest a value through an edit constraint and re-propagate.
Planner.prototype.suggestValue = function (edit, value) {
  edit.suggested = value;
  this.currentMark = this.currentMark + 1;
  edit.mark = this.currentMark;
  var v = edit.v;
  if (v.determinedBy !== edit) {
    v.determinedBy = edit;
    v.walkStrength = edit.strength;
  }
  this.executeCount = this.executeCount + 1;
  edit.execute();
  this.propagateFrom(v);
};

// ---------------------------------------------------------------------------
// Benchmark drivers
// ---------------------------------------------------------------------------

// A chain of n variables tied together by required-strength equalities, held
// by weak stays, with a strong edit on the head. Suggesting a value must
// propagate through the entire chain.
function chainTest(n) {
  var planner = new Planner();
  var vars = [];
  var i;

  for (i = 0; i < n; i++) {
    vars.push(new Variable("c" + i));
  }
  for (i = 1; i < n; i++) {
    planner.addConstraint(new EqualityConstraint(vars[i - 1], vars[i], Strength.REQUIRED));
  }
  for (i = 0; i < n; i++) {
    planner.addConstraint(new StayConstraint(vars[i], Strength.WEAK_DEFAULT));
  }

  var edit = new EditConstraint(vars[0], Strength.STRONG_PREFERRED);
  planner.addConstraint(edit);

  for (i = 0; i < n; i++) {
    planner.suggestValue(edit, i + 1);
  }

  var sum = 0;
  for (i = 0; i < n; i++) {
    sum = sum + vars[i].value;
  }

  return [sum, planner];
}

// A chain of scale and offset constraints with a weaker default strength, so
// the planner must resolve competing determiners.
function projectionTest(n) {
  var planner = new Planner();
  var vars = [];
  var i;

  for (i = 0; i < n; i++) {
    vars.push(new Variable("p" + i));
  }
  for (i = 1; i < n; i++) {
    if ((i & 1) === 1) {
      planner.addConstraint(
        new ScaleConstraint(vars[i - 1], 2, 1, vars[i], Strength.STRONG_DEFAULT));
    } else {
      planner.addConstraint(
        new OffsetConstraint(vars[i - 1], 3, vars[i], Strength.STRONG_DEFAULT));
    }
  }
  for (i = 0; i < n; i++) {
    planner.addConstraint(new StayConstraint(vars[i], Strength.WEAK_DEFAULT));
  }

  var edit = new EditConstraint(vars[0], Strength.PREFERRED);
  planner.addConstraint(edit);

  for (i = 0; i < n; i++) {
    planner.suggestValue(edit, (i + 1) * 2);
  }

  var sum = 0;
  for (i = 0; i < n; i++) {
    sum = sum + vars[i].value;
  }

  return [sum, planner];
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

var CHAIN_N = 200;
var PROJECTION_N = 40;
var REPEAT = 200;

function main() {
  var r;
  var chainSum = 0;
  var projSum = 0;
  var adds = 0;
  var removes = 0;
  var executes = 0;
  var lastPlanner = null;

  for (r = 0; r < REPEAT; r++) {
    var a = chainTest(CHAIN_N);
    var b = projectionTest(PROJECTION_N);
    chainSum = a[0];
    projSum = b[0];
    lastPlanner = b[1];
    adds = adds + a[1].addCount + b[1].addCount;
    removes = removes + a[1].removeCount + b[1].removeCount;
    executes = executes + a[1].executeCount + b[1].executeCount;
  }

  // Fold the results into a single integer checksum.
  var checksum = (chainSum * 1000003 + projSum) % 2147483647;
  checksum = (checksum * 31 + (adds % 100000)) % 2147483647;
  checksum = (checksum * 31 + (removes % 100000)) % 2147483647;
  checksum = (checksum * 31 + (executes % 1000000)) % 2147483647;

  OUT("delta-blue: chain=" + CHAIN_N + " projection=" + PROJECTION_N +
      " repeat=" + REPEAT);
  OUT("  chain sum      = " + chainSum);
  OUT("  projection sum = " + projSum);
  OUT("  planner adds/removes/executes = " + adds + "/" + removes + "/" + executes);
  OUT("  checksum       = " + checksum);

  return checksum;
}

var __t0 = NOW();
var __result = main();
var __t1 = NOW();

OUT("BENCH delta-blue checksum=" + __result);
OUT("BENCH delta-blue time_ms=" + (__t1 - __t0));
