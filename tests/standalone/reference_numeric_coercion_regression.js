function check(v,m){if(!v)throw new Error(m);}
check((Object(5n)&Object(3n))===1n,"two boxed BigInts convert to numeric");
check(-Object(3n)===-3n,"boxed BigInt unary minus");
check(1n in {"1":true},"BigInt property key");
check(Object(1n) instanceof Object,"BigInt wrapper instance");
check((0n || 42)===42,"BigInt logical operator");
check(typeof Math==="object","namespace typeof");
check(5%Infinity===5,"infinite divisor remainder");
check(Object.prototype.hasOwnProperty.call(Object.assign(new String("a"),{5:3}),"5"),"ordinary String index ownership");
check(BigInt("\uFEFF123")===123n,"ECMAScript BigInt whitespace");
let numericTrace=[];
check(({valueOf(){numericTrace.push("left");return 5n}}+{valueOf(){numericTrace.push("right");return 3n}})===8n,"both operands yield BigInt");
check(numericTrace.join(",")==="left,right","numeric coercion order");

print("REFERENCE_NUMERIC_COERCION_OK");
