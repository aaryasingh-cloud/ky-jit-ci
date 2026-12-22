// Independent standalone differential regression, not part of Test262.
const out = typeof print === "function" ? print : s => console.log(s);
let checks = 0;
function eq(a, b) {
  ++checks;
  if (!Object.is(a, b)) throw new Error("check " + checks + ": " + a + " != " + b);
}
function same(a, b) { eq(JSON.stringify(a), JSON.stringify(b)); }
async function microtasks() {
  let a = [];
  const p = Promise.resolve().then(() => a.push(2));
  a.push(1);
  await p;
  same(a, [1, 2]);
  same(await Promise.all([Promise.resolve(3), 4]), [3, 4]);
  const r = await Promise.allSettled([Promise.reject(7), 8]);
  eq(r[0].reason, 7);
  eq(r[1].value, 8);
  async function* g() { yield 1; yield Promise.resolve(2); }
  let s = 0;
  for await (const x of g()) s += x;
  eq(s, 3);
}
function unicodeReplace() {
  eq("a😀b".replace(/./gu, "x"), "xxx");
  const positions=[];
  eq("a😀b".replace(/./gu, (m, i) => { positions.push(i); return "x"; }), "xxx");
  same(positions, [0, 1, 3]);
  eq("a😀b".replace(/😀/u, "[$`][$']"), "a[a][b]b");
}
function weakmap() {
  const m = new WeakMap(), a = {};
  eq(m.has(a), false);
  eq(m.set(a, 42), m);
  eq(m.get(a), 42);
  eq(m.delete(a), true);
  eq(m.has(a), false);
  eq(m.set(a, 7).get(a), 7);
}
(async () => {
  const tests = [["unicode", unicodeReplace], ["microtasks", microtasks], ["weakmap", weakmap]];
  for (const [name, fn] of tests) {
    const before = checks;
    await fn();
    if (checks === before) throw new Error("zero assertions: " + name);
    out("PASS " + name + " checks=" + (checks - before));
  }
  eq(checks, 15);
  out("TORTURE_COMPLETE checks=" + checks);
})().catch(e => { out("TORTURE_FAILURE " + e); throw e; });
