let check = 0;
for (let i = 0; i < 500000; i++) {
  const first = {value:i};
  const alias = first;
  if (alias !== first || first.value !== i) throw new Error("ordinary identity lost");
  check += (alias.value & 1);
}
check;
