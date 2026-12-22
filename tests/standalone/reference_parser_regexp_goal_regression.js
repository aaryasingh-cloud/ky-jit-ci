function check(v){if(!v)throw Error("lexical goal mismatch");}
if (true) /a/.test("a");
for(var i=0;i<3;i++) /a/.test("a");
while(false) /a/.test("a");
for(var j=0;j<1;j++){}
check(/a/.test("a"));
for(var k=0;k<1;k++) /1n/.test("1n");
function sloppy(await){return await / 2;}
check(sloppy(6)===3);
var o={if:function(){return 12},for:function(){return 24}};
check(o.if(1) / 3 / 2 === 2);
check(o.for(1) / 3 / 2 === 4);
check((12) / 3 / 2 === 2);
check(010/2===4);
check((function f(){return 8})() / 2 === 4);
print("regexp-lexical-goal-ok");
