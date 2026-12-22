// Independent ECMA Array [[Call]] regression. No native shell APIs required.
function check(x,m){if(!x)throw new Error(m);}
var receiver={sentinel:17};
var a=Array.call(receiver,1,2,3);
check(Array.isArray(a)&&a.join(',')==='1,2,3','call');
check(Object.keys(receiver).join(',')==='sentinel','receiver mutation');
var b=Array.apply(receiver,[4,5]);check(Array.isArray(b)&&b.join(',')==='4,5','apply');
var c=Reflect.apply(Array,receiver,[3]);check(Array.isArray(c)&&c.length===3&&!(0 in c),'sparse length');
var d=Array.call(receiver,'3');check(d.length===1&&d[0]==='3','string argument');
class NonArray { constructor(){Array.apply(this,arguments);} }
var obj=new NonArray(1,2,3);check(obj instanceof NonArray&&!Array.isArray(obj),'nonarray constructor');
var out=Array.prototype.concat.call(obj,4,5,6);check(out.length===4&&out[0]===obj&&out[3]===6,'concat');
function Custom(n){this.length=n;}
var e=Array.of.call(Custom,1,2);check(e instanceof Custom&&e.length===2&&e[0]===1&&e[1]===2,'static receiver preserved');
var f=Array.from.call(Custom,{0:7,length:1});check(f instanceof Custom&&f[0]===7&&f.length===1,'from receiver preserved');
print('ARRAY_CTOR_THIS_OK');
