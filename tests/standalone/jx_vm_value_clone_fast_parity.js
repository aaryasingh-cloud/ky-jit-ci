// Strict VM register-copy parity: primitives, handles and owned payloads.
function check(x, expected, label) {
  if (x !== expected) throw new Error('copy ' + label);
}
function passthrough(x) {
  var tmp = x;
  return tmp;
}
check(passthrough(undefined), undefined, 'undefined');
check(passthrough(null), null, 'null');
check(passthrough(true), true, 'boolean');
check(passthrough(42), 42, 'int32');
check(passthrough(-123.5), -123.5, 'float');
var zero = passthrough(-0);
if (1 / zero !== -Infinity) throw new Error('negative zero lost');
var nan = passthrough(NaN);
if (nan === nan) throw new Error('NaN lost');
var str = 'alpha' + 'beta';
check(passthrough(str), str, 'string');
var loneSurrogate = String.fromCharCode(0xD800);
check(passthrough(loneSurrogate).charCodeAt(0), 0xD800, 'lone surrogate');
var obj = { score: 9 };
check(passthrough(obj), obj, 'object identity');
var clos = function(x) { return x + obj.score; };
check(passthrough(clos)(2), 11, 'closure identity');
var sym = Symbol('id');
check(passthrough(sym), sym, 'symbol identity');
var bound = Array.prototype.push.bind([]);
check(passthrough(bound)(1), 1, 'bound builtin');
print('JX_VALUE_CLONE_FAST_PASS');
