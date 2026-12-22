// Function parameter joins multiple object shapes, forcing runtime-shape for-in.
function emitKeys(o) {
  for (var k in o) print(k);
}
emitKeys({b:1,a:2});
emitKeys({2:1,0:2,z:3});
emitKeys({x:1,y:2,w:3});
