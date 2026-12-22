'use strict';
function check(x,m){if(!x)throw Error(m)}
const base={value:73,get inherited(){return this.tag},set inherited(v){this.tag=v}};
let leaf=base;for(let i=0;i<600;i++)leaf=Object.create(leaf);leaf.tag=42;
check(leaf.value===73,'deep get');check('value' in leaf,'deep has');check(base.isPrototypeOf(leaf),'deep isPrototypeOf');check(Reflect.get(leaf,'inherited',{tag:88})===88,'deep Reflect.get receiver');leaf.inherited=99;check(leaf.tag===99&&!Object.hasOwn(leaf,'inherited'),'deep setter');check(Object.prototype.__lookupGetter__.call(leaf,'inherited')===Object.getOwnPropertyDescriptor(base,'inherited').get,'deep lookup');check(Reflect.setPrototypeOf(base,leaf)===false,'deep cycle rejected');check(Object.getPrototypeOf(base)===Object.prototype,'cycle rejection preserves prototype');
function F(){};const o=Object.create(F);Object.preventExtensions(o);check(Reflect.setPrototypeOf(o,null)===false,'nonextensible rejected');check(Object.getPrototypeOf(o)===F,'rejected change preserves function prototype');check(Reflect.setPrototypeOf(o,F)===true,'same prototype permitted');
let a={}, b=Object.create(a);Object.setPrototypeOf(F,b);check(Reflect.setPrototypeOf(a,F)===false,'mixed function cycle rejected');
print('DEEP_PROTO_OK');
