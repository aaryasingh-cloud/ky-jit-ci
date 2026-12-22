// Signed and unsigned constant shifts on runtime integer values.
var a = [-2147483647 - 1, -123456789, -1, 0, 1, 65535, 2147483647];
for (var i=0;i<7;i++) {
  var x=a[i];
  print(x << (0));
  print(x >> (0));
  print(x >>> (0));
  print(x << (1));
  print(x >> (1));
  print(x >>> (1));
  print(x << (7));
  print(x >> (7));
  print(x >>> (7));
  print(x << (16));
  print(x >> (16));
  print(x >>> (16));
  print(x << (30));
  print(x >> (30));
  print(x >>> (30));
  print(x << (31));
  print(x >> (31));
  print(x >>> (31));
  print(x << (32));
  print(x >> (32));
  print(x >>> (32));
  print(x << (33));
  print(x >> (33));
  print(x >>> (33));
  print(x << (-1));
  print(x >> (-1));
  print(x >>> (-1));
}
