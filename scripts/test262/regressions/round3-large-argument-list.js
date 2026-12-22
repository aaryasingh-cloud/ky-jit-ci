var big=[];for(var i=0;i<24576;i++)big.push(65);
var s=String.fromCodePoint.apply(null,big);
if(s.length!==24576 || s[0]!=='A' || s[s.length-1]!=='A')throw Error('wrong many-arg String.fromCodePoint result');
print('PHASE_A_REFLECT_BUDGET_OK');
