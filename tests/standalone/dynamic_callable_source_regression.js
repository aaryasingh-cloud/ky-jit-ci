function check(b,m){if(!b)throw Error(m)}
const GF=Object.getPrototypeOf(function*(){}).constructor, AF=Object.getPrototypeOf(async function(){}).constructor, AGF=Object.getPrototypeOf(async function*(){}).constructor;
for(const [ctor,prefix] of [[Function,'function'],[GF,'function*'],[AF,'async function'],[AGF,'async function*']]){const f=ctor('a',' /* p */ b //','/* b */ ; //');check(f.toString()===prefix+' anonymous(a, /* p */ b //\n) {\n/* b */ ; //\n}','dynamic source '+prefix);check(f.name==='anonymous','dynamic name')}
check(Function('return typeof anonymous')()==='undefined','no invented name binding');
print('DYNAMIC_SOURCE_OK');
