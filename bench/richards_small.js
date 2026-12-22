// JX-IR benchmark suite — Richards OS simulator (small version for profiling)
//
// Kernel class: long-running dispatch loop, object allocation, polymorphic
// task-function dispatch. Exercises OSR (the loop runs for a long time before
// any optimizing tier could kick in).
// AGENTS.md §10: "richards (OSR / long loop)".
// CI gate P5: long-running loop reaches T1 via OSR-entry within 10^6 iters.
//
// A preemptive task scheduler over a fixed set of OS-like tasks (idle, workers,
// handlers, devices) that pass packets around. The scheduler is preemptive with
// a time quantum: on every quantum expiry the idle task is dispatched to
// account for unused CPU. The benchmark ends after COUNT idle dispatches.
//
// Deterministic: fixed task set, fixed packet routing, fixed quantum.
//
// No C equivalent: this kernel measures allocation, shape-guarded property
// access and polymorphic call dispatch, which are JX-IR tiering concerns
// rather than gcc -O2 codegen concerns.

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
// Kernel parameters.
// ---------------------------------------------------------------------------

var COUNT = 50000;   // idle dispatches before the benchmark ends (small for profiling)
var QUANTUM = 8;    // dispatches between idle-task turns

// Task states.
var IDLE = 0, READY = 1, RUNNING = 2, WAITING = 3, HELD = 4, SEND = 5;

// Packet kinds.
var KIND_WORK = 0, KIND_DEVICE = 1;

var DATA_SIZE = 4;

// ---------------------------------------------------------------------------
// Packet
// ---------------------------------------------------------------------------

function Packet(link, id, kind, a, b, c, d) {
  this.link = link;
  this.id = id;
  this.kind = kind;
  this.a = a;
  this.b = b;
  this.c = c;
  this.d = d;
}

// Append to the tail of a packet list.
function appendPacket(tail, pk) {
  if (tail === null) {
    return pk;
  }
  var p = tail;
  while (p.link !== null) {
    p = p.link;
  }
  p.link = pk;
  pk.link = null;
  return tail;
}

// ---------------------------------------------------------------------------
// TaskControlBlock
// ---------------------------------------------------------------------------

function TaskControlBlock(scheduler, id, priority, input, fn) {
  this.scheduler = scheduler;
  this.id = id;
  this.priority = priority;
  this.input = input;
  this.fn = fn;
  this.state = IDLE;
  this.taskHolding = null;
  this.link = null;
  this.queued = false;
}

TaskControlBlock.prototype.markAsHeld = function () { this.state = HELD; };
TaskControlBlock.prototype.markAsWaiting = function () { this.state = WAITING; };
TaskControlBlock.prototype.markAsRunning = function () { this.state = RUNNING; };
TaskControlBlock.prototype.markAsReady = function () { this.state = READY; };
TaskControlBlock.prototype.markAsSuspended = function () { this.state = IDLE; };
TaskControlBlock.prototype.markAsSend = function () { this.state = SEND; };

TaskControlBlock.prototype.run = function () {
  this.markAsRunning();
  this.fn(this);
};

// ---------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------

function Scheduler() {
  this.queue = null;
  this.taskTable = [];
  this.currentTcb = null;
  this.currentTask = -1;
  this.holdingCount = 0;
  this.queueCount = 0;
  this.dispatchCount = 0;
  this.packetCount = 0;
}

Scheduler.prototype.createTask = function (id, priority, input, fn) {
  var tcb = new TaskControlBlock(this, id, priority, input, fn);
  this.taskTable[id] = tcb;
  return tcb;
};

// Priority-ordered insert (higher priority first). A task already in the ready
// queue is not inserted twice; its packet is simply delivered to its input.
Scheduler.prototype.addTask = function (tcb) {
  if (tcb.queued) {
    return;
  }
  tcb.queued = true;
  tcb.link = null;
  this.queueCount = this.queueCount + 1;

  if (this.queue === null) {
    this.queue = tcb;
    return;
  }
  if (tcb.priority > this.queue.priority) {
    tcb.link = this.queue;
    this.queue = tcb;
    return;
  }
  var p = this.queue;
  while (p.link !== null && p.link.priority >= tcb.priority) {
    p = p.link;
  }
  tcb.link = p.link;
  p.link = tcb;
};

// Deliver a packet to a task and make it ready.
Scheduler.prototype.sendPacket = function (tcb, pk) {
  tcb.input = appendPacket(tcb.input, pk);
  tcb.markAsReady();
  this.addTask(tcb);
};

// Release a task that was waiting on another task.
Scheduler.prototype.release = function (tcb) {
  if (tcb.state === WAITING || tcb.state === HELD) {
    tcb.markAsReady();
    this.addTask(tcb);
  }
};

// One dispatch step. Returns null once the benchmark is complete.
Scheduler.prototype.schedule = function () {
  if (this.holdingCount >= COUNT) {
    return null;
  }

  this.dispatchCount = this.dispatchCount + 1;

  // Preemptive time quantum: the idle task gets a turn every QUANTUM
  // dispatches to account for unused CPU.
  if (this.dispatchCount % QUANTUM === 0) {
    this.currentTcb = this.taskTable[0];
    this.currentTask = 0;
    this.taskTable[0].run();
    return this;
  }

  var tcb = this.queue;
  if (tcb === null) {
    // Nothing ready: idle.
    this.currentTcb = this.taskTable[0];
    this.currentTask = 0;
    this.taskTable[0].run();
    return this;
  }

  // Pop the head.
  this.queue = tcb.link;
  tcb.link = null;
  tcb.queued = false;

  this.currentTcb = tcb;
  this.currentTask = tcb.id;
  tcb.run();
  return this;
};

// ---------------------------------------------------------------------------
// Task functions
// ---------------------------------------------------------------------------

function idleTask(tcb) {
  tcb.markAsHeld();
  var sched = tcb.scheduler;
  sched.holdingCount = sched.holdingCount + 1;
}

// A worker takes one packet and hands it to a handler (WORK) or a device
// (DEVICE), then blocks until that task releases it.
function workTask(tcb) {
  var pk = tcb.input;
  if (pk === null) {
    tcb.markAsSuspended();
    return;
  }
  tcb.input = pk.link;
  pk.link = null;

  var sched = tcb.scheduler;
  sched.packetCount = sched.packetCount + 1;

  var target;
  if (pk.kind === KIND_DEVICE) {
    target = sched.taskTable[8 + (tcb.id % 2)];
  } else {
    target = sched.taskTable[6 + (tcb.id % 2)];
  }

  tcb.markAsWaiting();
  tcb.taskHolding = target;
  sched.sendPacket(target, pk);
}

// A handler processes a WORK packet and hands it on to a worker.
function handlerTask(tcb) {
  var pk = tcb.input;
  if (pk === null) {
    tcb.markAsSuspended();
    return;
  }
  tcb.input = pk.link;
  pk.link = null;

  // Deterministic "processing".
  pk.b = pk.b + pk.a;
  pk.c = pk.c + 1;
  pk.d = (pk.d + pk.b) % 1024;

  var sched = tcb.scheduler;
  var w = sched.taskTable[1 + (pk.id % 5)];
  pk.id = (pk.id + 1) % 5;

  sched.sendPacket(w, pk);

  // Release the task that handed us this packet.
  var held = tcb.taskHolding;
  if (held !== null) {
    tcb.taskHolding = null;
    sched.release(held);
  }
  tcb.markAsSuspended();
}

// A device processes a DEVICE packet and hands it on to a worker.
function deviceTask(tcb) {
  var pk = tcb.input;
  if (pk === null) {
    tcb.markAsSuspended();
    return;
  }
  tcb.input = pk.link;
  pk.link = null;

  // Deterministic "processing".
  pk.a = pk.a + 1;
  pk.c = pk.c + 2;
  pk.d = (pk.d + pk.c) % 2048;

  var sched = tcb.scheduler;
  var w = sched.taskTable[1 + (pk.id % 5)];
  pk.id = (pk.id + 2) % 5;

  sched.sendPacket(w, pk);

  var held = tcb.taskHolding;
  if (held !== null) {
    tcb.taskHolding = null;
    sched.release(held);
  }
  tcb.markAsSuspended();
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function runRichards() {
  var s = new Scheduler();

  // Idle task (lowest priority).
  s.createTask(0, 0, null, idleTask);

  // Worker tasks: 1 and 2 start with WORK packets, 3-5 with DEVICE packets.
  s.createTask(1, 1000, new Packet(null, 0, KIND_WORK, DATA_SIZE, 0, 0, 0), workTask);
  s.createTask(2, 1000, new Packet(null, 1, KIND_WORK, DATA_SIZE, 0, 0, 0), workTask);
  s.createTask(3, 1000, new Packet(null, 2, KIND_DEVICE, DATA_SIZE, 0, 0, 0), workTask);
  s.createTask(4, 1000, new Packet(null, 3, KIND_DEVICE, DATA_SIZE, 0, 0, 0), workTask);
  s.createTask(5, 1000, new Packet(null, 4, KIND_DEVICE, DATA_SIZE, 0, 0, 0), workTask);

  // Handler tasks.
  s.createTask(6, 2000, null, handlerTask);
  s.createTask(7, 2000, null, handlerTask);

  // Device tasks.
  s.createTask(8, 3000, null, deviceTask);
  s.createTask(9, 3000, null, deviceTask);

  // Make everything ready.
  var i;
  for (i = 0; i < 10; i++) {
    s.taskTable[i].markAsReady();
    s.addTask(s.taskTable[i]);
  }

  // Run until the idle task has been dispatched COUNT times.
  while (s.schedule() !== null) {
  }

  return s;
}

function main() {
  var s = runRichards();

  // Fold the observable state into a single integer checksum.
  var checksum = (s.queueCount * 31 + s.holdingCount) % 2147483647;
  checksum = (checksum * 31 + s.dispatchCount) % 2147483647;
  checksum = (checksum * 31 + s.packetCount) % 2147483647;

  OUT("richards: count=" + COUNT + " quantum=" + QUANTUM);
  OUT("  dispatches     = " + s.dispatchCount);
  OUT("  queue inserts  = " + s.queueCount);
  OUT("  idle holds     = " + s.holdingCount);
  OUT("  packets routed = " + s.packetCount);
  OUT("  checksum       = " + checksum);

  return checksum;
}

var __t0 = NOW();
var __result = main();
var __t1 = NOW();

OUT("BENCH richards checksum=" + __result);
OUT("BENCH richards time_ms=" + (__t1 - __t0));