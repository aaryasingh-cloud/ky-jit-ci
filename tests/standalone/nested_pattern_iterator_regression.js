'use strict';
function check(v,m){if(!v)throw Error(m)}
let x; function* g(){const vals={x:{}};let r;r={x:{x=yield}}=vals;check(r===vals,'RHS identity')};const it=g();check(!it.next().done,'nested yield');check(it.next(4).done&&x===4,'nested resume');
let v=11,y;({y=v}={});check(y===11,'identifier default');({y=y}={});check(y===11,'self default');
let rest;let log=[];let n=0;const src={[Symbol.iterator](){return this},next(){log.push('next');return n<3?{value:++n,done:false}:{done:true}},get slice(){throw Error('slice must not be used')}};[, ...rest]=src;check(rest.join(',')==='2,3'&&log.length===4,'iterator rest elision');
let failed=false;try{eval('({a=1})')}catch(e){failed=e instanceof SyntaxError}check(failed,'cover initializer invalid outside pattern');
print('NESTED_PATTERN_OK');
