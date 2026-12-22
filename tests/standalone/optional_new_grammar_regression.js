function check(v,m){if(!v)throw Error(m);}
for(const s of ['new C?.()', 'new o?.C()', 'new o?.[k]()', 'new new C()?.x']) {let e;try{eval(s);}catch(x){e=x;}check(e instanceof SyntaxError,s);}
function C(){this.x=5;} let o={C};check(new C()?.x===5,'explicit arguments');check(new (o?.C)().x===5,'parenthesized constructor');check((new C ? .5 : 1)===0.5,'decimal ternary');print('OPTIONAL_NEW_OK');
