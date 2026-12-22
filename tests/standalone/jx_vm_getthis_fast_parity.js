// Strict-VM-only GetThis parity, including nested, bound, strict, and arrow calls.
function assertEqual(actual, expected, label) {
  if (actual !== expected) throw new Error(label + ': got ' + String(actual));
}
function receiverTag() { return this.tag; }
var receiver = { tag: 41 };
assertEqual(receiverTag.call(receiver), 41, 'method receiver');

function outer() {
  function inner() { return this.tag; }
  return inner.call(this) + 1;
}
assertEqual(outer.call({ tag: 8 }), 9, 'nested receiver');

function strictThis() { 'use strict'; return this; }
assertEqual(strictThis.call(null), null, 'strict null this');
assertEqual(strictThis.call(9), 9, 'strict primitive this');

var bound = receiverTag.bind({ tag: 7 });
assertEqual(bound.call({ tag: 2 }), 7, 'bound call keeps this');

function arrowOuter() {
  var arrow = () => this.tag;
  return arrow();
}
assertEqual(arrowOuter.call({ tag: 6 }), 6, 'lexical arrow this');

function sloppyThis() { return this === globalThis; }
assertEqual(sloppyThis(), true, 'sloppy global this');

var nativeCtor = function (tag) { this.tag = tag; };
var instance = new nativeCtor(11);
assertEqual(receiverTag.call(instance), 11, 'constructed this');
print('JX_GETTHIS_FAST_PASS');
