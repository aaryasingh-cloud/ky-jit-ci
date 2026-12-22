function check(v,m){if(!v)throw Error(m);}
let o={a:{b:3}};check(delete o?.a?.b,'nested result');check(!('b' in o.a),'nested deletion');
let n=0;let obj={get a(){n++;return {x:1};}};check(delete obj?.a?.x,'getter result');check(n===1,'getter evaluated once');
let calls=0;let keys=0;function get(){calls++;return {p:1};}function key(){keys++;return 'p';}check(delete get()?.[key()],'computed delete');check(calls===1&&keys===1,'base/key once');check(delete null?.[key()],'null delete');check(keys===1,'short circuit key');
let locked={};Object.defineProperty(locked,'x',{value:1,configurable:false});check((delete locked?.x)===false,'nonconfigurable sloppy');check((delete (locked?.x))===false,'grouped nonconfigurable');let threw=false;try{(function(){'use strict';delete locked?.x;})();}catch(e){threw=e instanceof TypeError;}check(threw,'strict delete');
let group={x:1};check(delete ((group?.x)),'grouped');check(!('x' in group),'grouped removed');let ordinary={x:1};check(delete (ordinary==null?undefined:ordinary.x),'ordinary ternary');check('x' in ordinary,'ordinary ternary must not delete');
let obj2={m(){check(this===obj2,'receiver');calls++;}};check(delete obj2?.m?.(),'optional call');check(calls===2,'call exactly once');
let other={x:{y:2}};check(delete (other?.x).y,'outer reference');check(!('y' in other.x),'outer removed');
let hash={'#x':1};check(delete hash?.['#x'],'ordinary computed hash key');check(!('#x' in hash),'hash removed');
print('OPTIONAL_DELETE_OK');
