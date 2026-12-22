let object = {alpha:1, beta:2, gamma:3, delta:4};
let total=0;
for (let i=0;i<250000;i++) {
 total += object.alpha + object.beta + object.gamma + object.delta;
}
print(total);
