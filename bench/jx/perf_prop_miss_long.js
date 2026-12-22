let grand = {one: 1};
let parent = Object.create(grand);
parent.two = 2;
let child = Object.create(parent);
child.three = 3;
let total = 0;
for (let i = 0; i < 500000; i++) {
    if (child.absent === undefined) total++;
    total += child.one + child.two + child.three;
}
print(total);
