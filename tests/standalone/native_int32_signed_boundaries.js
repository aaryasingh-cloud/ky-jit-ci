// Ordinary numeric coercion through the signed 32-bit boundaries.
// Compare stdout against Node with print=console.log.
var a = 2147483647; var b = -2147483647;
for (var i=0;i<3;i++) { a=a+1; b=b-1; print(a|0); print(b|0); }
var c = 2147483647; var d = -2147483647;
for (var j=0;j<3;j++) { c=c+1; d=d-1; print(c>>0); print(d>>0); }
var e = 2147483647; var f = -2147483647;
for (var k=0;k<3;k++) { e=e+1; f=f-1; print(e^0); print(f^0); }
