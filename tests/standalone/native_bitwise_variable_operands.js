// Variable operands exercise native arithmetic rather than constant folding.
// Compare stdout with Node using globalThis.print = console.log.
var a = [-2147483648,-2147483647,-123456789,-1,0,1,65535,2147483647];
var b = [2147483647,1,-987654321,-1,0,31,-65536,-2147483648];
for (var i=0;i<8;i++) {
    var x=a[i], y=b[i];
    print(x & y); print(x | y); print(x ^ y);
}
