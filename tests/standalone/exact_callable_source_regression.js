function check(v,m){if(!v)throw Error(m)}
async /* a */ function /* b */ * /* c */ f /* d */ ( /* e */ x /* f */ ) /* g */ { /* h */ ; }
check(f.toString()==='async /* a */ function /* b */ * /* c */ f /* d */ ( /* e */ x /* f */ ) /* g */ { /* h */ ; }','declaration exact');
const key='m'; const o={async /* a */ * /* b */ [ /* c */ key /* d */ ] /* e */ () /* f */ { /* g */ }, get /* x */ a () {return 1}, set /* y */ a(v) { } };
check(o.m.toString()==='async /* a */ * /* b */ [ /* c */ key /* d */ ] /* e */ () /* f */ { /* g */ }','computed method exact');
check(Object.getOwnPropertyDescriptor(o,'a').get.toString()==='get /* x */ a () {return 1}','getter exact');check(Object.getOwnPropertyDescriptor(o,'a').set.toString()==='set /* y */ a(v) { }','setter exact');
const p = function /* a */ (x) { /* b */ return x; }, q = function (x){return x;};
check(p.toString()==='function /* a */ (x) { /* b */ return x; }'&&q.toString()==='function (x){return x;}','anonymous identity');
const arrow = x /* hi */ => x + 1;const ar2 = async (x) => {return x;};check(arrow.toString()==='x /* hi */ => x + 1'&&ar2.toString()==='async (x) => {return x;}','arrows exact');
class C /* before */ { static /* skip */ m () { /* note */ } n () {} }
check(C.toString()==='class C /* before */ { static /* skip */ m () { /* note */ } n () {} }','class exact');check(C.m.toString()==='m () { /* note */ }','static method exact');
function café /* accent */ () {return 'é'}; check(café.toString()==="function café /* accent */ () {return 'é'}",'utf8 span');
check(/\[native code\]/.test(p.bind(null).toString()),'bound native');let err=false;try{Function.prototype.toString.call({})}catch(e){err=e instanceof TypeError}check(err,'non-callable rejected');
print('EXACT_SOURCE_OK');
