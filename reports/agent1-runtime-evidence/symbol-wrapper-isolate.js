var s=Symbol("x"),o=Object(s);
print("primitive",typeof s,s===s);
print("boxed",typeof o,typeof o.valueOf(),o.valueOf()===s);
o.extra=1;print("extra",typeof o.valueOf(),o.valueOf()===s);
Object.seal(o);print("seal",typeof o.valueOf(),o.valueOf()===s);
Object.freeze(o);print("freeze",typeof o.valueOf(),o.valueOf()===s);
