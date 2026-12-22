// Native constant-shift regression. Compare stdout byte-for-byte with Node.
var a = -2147483648;
print(a << 1); print(a >> 1); print(a >>> 1);
print(a << 31); print(a >> 31); print(a >>> 31);
var b = -123456789;
print(b << 25); print(b >> 25); print(b >>> 25);
print(b << 14); print(b >> 14); print(b >>> 14);
print(b << 7); print(b >> 7); print(b >>> 7);
var c = -1;
print(c << 1); print(c >> 1); print(c >>> 1);
print(c << 31); print(c >> 31); print(c >>> 31);
var d = 2147483647;
print(d << 1); print(d >> 1); print(d >>> 1);
print(d << 31); print(d >> 31); print(d >>> 31);
var e = 123456789;
print(e << 25); print(e >> 25); print(e >>> 25);
print(e << 14); print(e >> 14); print(e >>> 14);
print(e << 7); print(e >> 7); print(e >>> 7);
