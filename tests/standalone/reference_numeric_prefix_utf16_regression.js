function same(a,b){if(!Object.is(a,b))throw Error("numeric prefix mismatch");}
for(var surrogate of ["\ud800","\udc00","\udc00\ud800","\ud83d\ude00"]){
 same(parseInt(surrogate+"42"),NaN);
 same(parseInt("42"+surrogate+"7"),42);
 same(parseInt("0xf"+surrogate+"f"),15);
 same(parseFloat(surrogate+"1.5"),NaN);
 same(parseFloat("1.5"+surrogate+"e2"),1.5);
 same(parseFloat("-0"+surrogate),-0);
 same(Number.parseInt({toString(){return "42"+surrogate;}}),42);
 same(Number.parseFloat({toString(){return "1.5"+surrogate;}}),1.5);
}
var order="";
same(parseInt({toString(){order+="s";return "42\ud800";}},{valueOf(){order+="r";return 10;}}),42);
same(order,"sr");
print("numeric-prefix-utf16-ok");
