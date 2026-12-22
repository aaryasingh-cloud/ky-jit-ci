let total = 0;
function outer(seed) {
  let captured = seed;
  function middle() {
    function inner() {
      let sum = 0;
      for (let j = 0; j < 200; j++) sum += captured;
      return sum;
    }
    return inner();
  }
  return middle();
}
for (let i = 0; i < 700; i++) total += outer(i);
print(total);
