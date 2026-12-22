// JetStream web-tooling-benchmark uses named function expressions named "of".
function check(value, expected) { if(value !== expected) throw new Error("expected " + expected + ", got " + value); }
var funcs = [function of(){return 42}, function undefined(){return 7}, function let(){return 9}, function* of(){yield 3}];
check(funcs[0](),42);check(funcs[0].name,"of");check(funcs[1](),7);check(funcs[1].name,"undefined");check(funcs[2](),9);check(funcs[3]().next().value,3);
var a = async function of(){return 1;}; var b = async function* undefined(){yield 2;};
check(a.name,"of");check(b.name,"undefined");
try { eval('(function let(){ "use strict"; })'); throw Error('strict let accepted'); } catch(e) { if (!(e instanceof SyntaxError)) throw e; }
print("contextual-function-benchmark-ok");
