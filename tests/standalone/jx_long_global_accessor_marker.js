// Global environment accessor lookup must not silently skip long names.
var accessorHits = 0;
Object.defineProperty(globalThis, 'shortGlobalAccessorProbe', {
  configurable: true,
  get: function () { accessorHits++; return 13; }
});
Object.defineProperty(globalThis, 'thisIsAnIntentionallyLongGlobalAccessorIdentifierAboveFortyBytes', {
  configurable: true,
  get: function () { accessorHits++; return 29; }
});
if (shortGlobalAccessorProbe !== 13) throw new Error('short accessor failed');
if (thisIsAnIntentionallyLongGlobalAccessorIdentifierAboveFortyBytes !== 29) {
  throw new Error('long accessor failed');
}
if (accessorHits !== 2) throw new Error('getter count mismatch ' + accessorHits);
print('JX_GLOBAL_LONG_ACCESSOR_PASS');
