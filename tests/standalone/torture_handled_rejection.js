const out = typeof print === "function" ? print : s => console.log(s);
const p = Promise.reject(7);
Promise.resolve().then(() => p.catch(v => {
  if (v !== 7) throw new Error("wrong rejection reason");
  out("HANDLED_COMPLETE");
}));
