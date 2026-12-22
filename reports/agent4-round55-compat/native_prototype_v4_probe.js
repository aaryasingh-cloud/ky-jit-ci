// Node reference / JX comparison for native callable function prototype chain.
function verify(n,v){if(!v)throw new Error('V4_PROTOTYPE_FAIL:'+n);print('V4_PROTOTYPE_PASS:'+n);}
verify('func_number',Function.prototype.isPrototypeOf(Number));
verify('obj_number',Object.prototype.isPrototypeOf(Number));
verify('func_string',Function.prototype.isPrototypeOf(String));
verify('func_boolean',Function.prototype.isPrototypeOf(Boolean));
verify('func_promise',Function.prototype.isPrototypeOf(Promise));
verify('func_regexp',Function.prototype.isPrototypeOf(RegExp));
verify('func_math_sqrt',Function.prototype.isPrototypeOf(Math.sqrt));
verify('func_number_isfinite',Function.prototype.isPrototypeOf(Number.isFinite));
verify('error_parent',Error.isPrototypeOf(TypeError));
verify('error_range',Error.isPrototypeOf(RangeError));
verify('obj_typeerror',Object.prototype.isPrototypeOf(TypeError));
verify('func_typeerror',Function.prototype.isPrototypeOf(TypeError));
verify('obj_regexp_instance',Object.prototype.isPrototypeOf(new RegExp('x')));
verify('regexp_instance',RegExp.prototype.isPrototypeOf(new RegExp('x')));
verify('func_math_false',!Function.prototype.isPrototypeOf(Math));
verify('func_object_false',!Function.prototype.isPrototypeOf({}));
verify('number_instance_false',!Function.prototype.isPrototypeOf(new Number(5)));
verify('null_arg_false',!Object.prototype.isPrototypeOf(null));
verify('primitive_arg_false',!Object.prototype.isPrototypeOf(42));
verify('object_self_false',!Object.prototype.isPrototypeOf(Object.prototype));
verify('object_plain',Object.prototype.isPrototypeOf({}));
print('V4_PROTOTYPE_DONE');
