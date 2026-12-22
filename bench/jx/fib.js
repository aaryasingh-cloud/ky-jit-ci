// fib(30) — recursive call-heavy kernel. JX-IR-compatible subset.
function fib(n) {
  if (n < 2) { return n; }
  return fib(n - 1) + fib(n - 2);
}
print(fib(30));
