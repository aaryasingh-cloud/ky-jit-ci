let total = 0;
let globalValue = 13;
function outer(seed) {
  let captured = seed;
  function middle() {
    let own = 3;
    function inner() {
      let sum = 0;
      for (let j = 0; j < 120; j++) {
        sum += captured + own + globalValue;
      }
      return sum;
    }
    return inner();
  }
  return middle();
}
for (let i = 0; i < 700; i++) total += outer(i);
print(total);
