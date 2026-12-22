// Register-copy and canonical object-handle identity under allocation churn.
function passthrough(x) { var copy = x; return copy; }
var kept = [];
var root = { label: 'original', count: 41 };
var alias = passthrough(root);
for (var i = 0; i < 30000; i++) {
  var next = { count: i, child: { count: i + 1 } };
  if (i % 2048 === 0) kept.push(passthrough(next));
  // Repeatedly copy the same live object across function-frame boundaries.
  if (i % 509 === 0) alias = passthrough(alias);
}
if (alias !== root || root.label !== 'original' || alias.count !== 41) {
  throw new Error('root identity or fields lost');
}
var checksum = 0;
for (var j = 0; j < kept.length; j++) {
  if (passthrough(kept[j]) !== kept[j]) throw new Error('alias identity changed');
  checksum += kept[j].count;
}
if (checksum !== 215040) throw new Error('wrong checksum: ' + checksum);
print('JX_VALUE_CLONE_GC_PASS');
