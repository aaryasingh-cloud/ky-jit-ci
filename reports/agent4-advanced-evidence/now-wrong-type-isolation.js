function probe(label, f) {
  print(label);
  try { print(f()); } catch (e) { print(e.name); print(e.message); }
}
probe("Duration constructor",()=>new Temporal.Duration());
probe("null",()=>Temporal.Now.plainDateISO(null));
probe("true",()=>Temporal.Now.plainDateISO(true));
probe("empty",()=>Temporal.Now.plainDateISO(""));
probe("number",()=>Temporal.Now.plainDateISO(1));
probe("BigInt",()=>Temporal.Now.plainDateISO(1n));
probe("Symbol",()=>Temporal.Now.plainDateISO(Symbol()));
probe("object",()=>Temporal.Now.plainDateISO({}));
probe("Duration argument",()=>Temporal.Now.plainDateISO(new Temporal.Duration()));
