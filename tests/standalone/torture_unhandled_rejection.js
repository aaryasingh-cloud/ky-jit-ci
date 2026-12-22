async function fail() {
  await Promise.resolve(1);
  throw new Error("unhandled rejection gate");
}
fail();
