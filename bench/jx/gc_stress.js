// GC stress for the weak-collection key index.
//
// Part 1: 180 000 groups (Object.groupBy / Map.groupBy), so the collector runs
//         many times over a large, group-keyed graph while the heap churns.
// Part 2: weak collections across many collections with interleaved inserts,
//         deletions and live-key verification — the arm that would break if a
//         stale key-index position survived a sweep.
// Part 3: a delete/re-add churn on one WeakMap, verifying every live answer.
//
// Output is a small fixed list of `ok` lines plus a final checksum line, so it
// is also a differential against node.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
var n = 0;
function ok(c, l) { n++; out((c ? "ok " : "FAIL ") + n + " " + l); }
function churn(k) {
  var junk = [];
  for (var i = 0; i < k; i++) junk.push({ i: i, s: "y" + i });
  if (typeof gc === "function") gc();
  return junk.length;
}

// ---- part 1: 180 000 groups -----------------------------------------
(function () {
  var GROUPS = 180000, items = [], i;
  for (i = 0; i < GROUPS; i++) items.push({ k: "g" + i, v: i });
  var byKey = Object.groupBy(items, function (x) { return x.k; });
  var names = Object.keys(byKey);
  ok(names.length === GROUPS, "groupBy: 180 000 distinct groups");
  var sum = 0;
  for (i = 0; i < GROUPS; i += 10000) sum += byKey["g" + i][0].v;
  ok(sum === 1530000, "groupBy: sampled group contents");
  var m = Map.groupBy(items, function (x) { return x.v % 1000; });
  ok(m.size === 1000, "Map.groupBy: 1 000 buckets");
  var total = 0;
  for (var e of m) total += e[1].length;
  ok(total === GROUPS, "Map.groupBy: every item landed once");
  var again = 0;
  for (i = 0; i < GROUPS; i += 5000) if (byKey["g" + i][0].k === "g" + i) again++;
  ok(again === 36, "groupBy: keys still resolve after the churn");
})();

// ---- part 2: weak collections across collections ---------------------
(function () {
  var wm = new WeakMap(), ws = new WeakSet(), live = [], want = [], i, round;
  for (i = 0; i < 2000; i++) {
    var o = { i: i };
    wm.set(o, i);
    ws.add(o);
    if (i % 20 === 0) { live.push(o); want.push(i); }   // 100 keys kept rooted
  }
  for (round = 0; round < 6; round++) {
    churn(4000);
    var hits = 0, sum = 0;
    for (i = 0; i < live.length; i++) {
      if (wm.get(live[i]) === want[i]) hits++;
      if (ws.has(live[i])) sum++;
    }
    ok(hits === live.length, "round " + round + ": every live key answers its own value");
    ok(sum === live.length, "round " + round + ": every live member answers");
    // Interleave: a fresh key inserted after the collection is found now, and
    // is still found after the NEXT collection.
    var f = { i: -1, round: round };
    wm.set(f, 1000 + round);
    ws.add(f);
    ok(wm.get(f) === 1000 + round && ws.has(f), "round " + round + ": post-collection insert found");
    live.push(f); want.push(1000 + round);  // root it for the next rounds
  }
  var wmhits = 0;
  for (i = 0; i < live.length; i++) if (wm.has(live[i])) wmhits++;
  ok(wmhits === live.length, "after 6 collections every rooted key is present");
  // Delete half through the rebuilt index; the other half must be untouched.
  var del = 0;
  for (i = 0; i < live.length; i += 2) if (wm.delete(live[i])) del++;
  ok(del === Math.floor((live.length + 1) / 2), "delete half of the live keys");
  churn(4000);
  var survive = 0;
  for (i = 1; i < live.length; i += 2) if (wm.has(live[i])) survive++;
  ok(survive === Math.floor(live.length / 2), "the undeleted half survives a collection");
  var dead = 0;
  for (i = 0; i < live.length; i += 2) if (wm.has(live[i])) dead++;
  ok(dead === 0, "the deleted half stays gone");
})();

// ---- part 3: one-key churn ------------------------------------------
(function () {
  var wm = new WeakMap(), k = {}, i, sum = 0;
  for (i = 0; i < 3000; i++) {
    wm.set(k, i);
    sum += wm.get(k);
    if (i % 500 === 0) churn(2000);
  }
  ok(sum === 4498500, "one-key churn: 3 000 read-back values");
  ok(wm.has(k) === true, "one-key churn: the key is present at the end");
  wm.delete(k);
  ok(wm.has(k) === false, "one-key churn: deleted at the end");
})();

out("GCSTRESS assertions=" + n);
