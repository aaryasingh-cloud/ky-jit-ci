// JSON.parse reviver + {source} context tests for the JX-VM bytecode path
// (ES §24.5.1 InternalizeJSONProperty, json-parse-with-source).
//
// The reviver walk is a parked ReflectContinuation state machine: every
// guest-observable step (property read, key enumeration, child
// define/delete, the reviver call) suspends the walk, so these tests also
// pin the re-entrancy, abrupt-completion and GC-safety contracts.
//
// Each program returns a value that is compared against node's answer.

use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

fn str_of(s: &str) -> Value {
    Value::String(s.to_string().into())
}

#[test]
fn reviver_called_bottom_up_in_key_order() {
    // Object: integer-like keys ascend first, then insertion order, then the
    // root. Array: index order, then the root.
    let s = r#"
        var calls = [];
        function reviver(name, val) { calls.push(name); return val; }
        JSON.parse('{"p1":0,"p2":0,"p1":0,"2":0,"1":0}', reviver);
        var obj = calls.join(',');
        calls = [];
        JSON.parse('[1,[2,3],{"a":4}]', reviver);
        return obj + '|' + calls.join(',');
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("1,2,p1,p2,|0,0,1,1,a,2,"));
}

#[test]
fn reviver_receives_holder_as_this_and_value() {
    let s = r#"
        var log = [];
        JSON.parse('{"a":{"b":1}}', function (k, v) {
            log.push(k + ':' + (typeof this === 'object')
                + ':' + (k === '' ? this[''] === v : true));
            return v;
        });
        return log.join('|');
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("b:true:true|a:true:true|:true:true"));
}

#[test]
fn reviver_root_holder_is_plain_object() {
    // The synthetic root is an ordinary object with %Object.prototype%, one
    // own "" data property, and an inherited "" setter must never run.
    let s = r#"
        var setterRan = false;
        Object.defineProperty(Object.prototype, '', {
            set: function () { setterRan = true; },
            configurable: true
        });
        var wrapper;
        var out = JSON.parse('2', function () { wrapper = this; return 7; });
        var ok = !setterRan
            && typeof wrapper === 'object'
            && Object.getPrototypeOf(wrapper) === Object.prototype
            && Object.getOwnPropertyNames(wrapper).length === 1
            && Object.isExtensible(wrapper)
            && wrapper[''] === 2
            && out === 7;
        delete Object.prototype[''];
        return ok;
    "#;
    assert_eq!(run_source(s).unwrap(), Value::Bool(true));
}

#[test]
fn reviver_context_source_for_primitive_literals() {
    // The source is the exact original text: numbers keep their token,
    // strings keep their quotes and escapes.
    let s = r#"
        var log = [];
        function reviver(k, v, context) {
            log.push(k + '=' + (context && context.source));
            return v;
        }
        JSON.parse('1.10e+2', reviver);
        JSON.parse('"a\\u0041b"', reviver);
        JSON.parse('null', reviver);
        JSON.parse('true', reviver);
        JSON.parse('-0', reviver);
        return log.join('|');
    "#;
    assert_eq!(
        run_source(s).unwrap(),
        str_of("=1.10e+2|=\"a\\u0041b\"|=null|=true|=-0")
    );
}

#[test]
fn reviver_context_has_no_source_for_containers() {
    let s = r#"
        var log = [];
        JSON.parse('{"a":[1,{"b":"x"}]}', function (k, v, context) {
            var keys = Object.getOwnPropertyNames(context);
            log.push(k + ':' + keys.length + ':' + (keys.length ? context.source : '-'));
            return v;
        });
        return log.join('|');
    "#;
    // Containers get an empty context; only primitives carry `source`.
    assert_eq!(
        run_source(s).unwrap(),
        str_of("0:1:1|b:1:\"x\"|1:0:-|a:0:-|:0:-")
    );
}

#[test]
fn reviver_context_source_disappears_after_forward_modification() {
    // A value the reviver itself installed has no source text.
    let s = r#"
        var log = [];
        var out = JSON.parse('[1,[]]', function reviver(k, v, { source }) {
            log.push(k + '|' + JSON.stringify(v) + '|' + source);
            if (v === 1) { this[1].push('barf'); }
            return this[k];
        });
        return log.join(';');
    "#;
    assert_eq!(
        run_source(s).unwrap(),
        str_of("0|1|1;0|\"barf\"|undefined;1|[\"barf\"]|undefined;|[1,[\"barf\"]]|undefined")
    );
}

#[test]
fn reviver_undefined_result_deletes_property() {
    let s = r#"
        var out = JSON.parse('{"a":1,"b":2,"c":3}', function (k, v) {
            return k === 'b' ? undefined : v;
        });
        return Object.getOwnPropertyNames(out).join(',') + ':' + JSON.stringify(out);
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("a,c:{\"a\":1,\"c\":3}"));
}

#[test]
fn reviver_undefined_result_deletes_array_element() {
    let s = r#"
        var out = JSON.parse('[0,1,2]', function (k, v) {
            return k === '1' ? undefined : v;
        });
        return out.length + ':' + (1 in out) + ':' + JSON.stringify(out);
    "#;
    // Deleting index 1 leaves a hole: length stays 3, `1 in out` is false.
    assert_eq!(run_source(s).unwrap(), str_of("3:false:[0,null,2]"));
}

#[test]
fn reviver_result_replaces_value() {
    let s = r#"
        var out = JSON.parse('{"a":1,"b":[2]}', function (k, v) {
            if (k === 'a') { return 'A'; }
            if (k === 'b') { return { wrapped: v }; }
            return v;
        });
        return JSON.stringify(out);
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("{\"a\":\"A\",\"b\":{\"wrapped\":[2]}}"));
}

#[test]
fn reviver_abrupt_completion_propagates() {
    let s = r#"
        var ran = 0;
        try {
            JSON.parse('{"a":1}', function () { ran++; throw new RangeError('boom'); });
            return 'no-throw';
        } catch (e) {
            return (e instanceof RangeError) + ':' + ran + ':' + e.message;
        }
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("true:1:boom"));
}

#[test]
fn reviver_getter_abrupt_completion_propagates() {
    // The reviver installs a throwing getter for a later key: the walk's
    // Get(holder, name) must observe it.
    let s = r#"
        try {
            JSON.parse('[0,0]', function (k) {
                if (k === '0') {
                    Object.defineProperty(this, '1', { get: function () { throw new TypeError('g'); } });
                }
                return this[k];
            });
            return 'no-throw';
        } catch (e) { return e instanceof TypeError; }
    "#;
    assert_eq!(run_source(s).unwrap(), Value::Bool(true));
}

#[test]
fn reviver_proxy_own_keys_abrupt_completion_propagates() {
    let s = r#"
        var badKeys = new Proxy({}, { ownKeys: function () { throw new Test262ErrorShim(); } });
        function Test262ErrorShim() {}
        try {
            JSON.parse('[0,0]', function () { this[1] = badKeys; });
            return 'no-throw';
        } catch (e) { return e instanceof Test262ErrorShim; }
    "#;
    assert_eq!(run_source(s).unwrap(), Value::Bool(true));
}

#[test]
fn reviver_proxy_delete_and_define_traps_run() {
    let s = r#"
        var log = [];
        var badDelete = new Proxy({ a: 1 }, {
            deleteProperty: function (t, k) { log.push('del:' + k); delete t[k]; return true; }
        });
        var out = JSON.parse('[0,0]', function (k, v) {
            if (k === '0') { this[1] = badDelete; }
            if (k === 'a') { return undefined; }
            return v;
        });
        return log.join(',') + '|' + JSON.stringify(out);
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("del:a|[0,{}]"));
}

#[test]
fn reviver_proxy_define_trap_abrupt_completion_propagates() {
    let s = r#"
        var badDefine = new Proxy([null], {
            defineProperty: function () { throw new E(); }
        });
        function E() {}
        try {
            JSON.parse('["first", null]', function (_, value) {
                if (value === 'first') { this[1] = badDefine; }
                return value;
            });
            return 'no-throw';
        } catch (e) { return e instanceof E; }
    "#;
    assert_eq!(run_source(s).unwrap(), Value::Bool(true));
}

#[test]
fn reviver_walks_revived_proxy_as_its_target_kind() {
    // IsArray follows the Proxy target chain without running a trap: an
    // object proxy is walked by key, an array proxy by index.
    let s = r#"
        var visitedOther = false;
        var objectProxy = new Proxy({ length: 0, other: 0 }, {});
        JSON.parse('[null, null]', function (name, val) {
            if (name === 'other') { visitedOther = true; }
            this[1] = objectProxy;
            return val;
        });
        var first = visitedOther;
        visitedOther = false;
        var arrayProxy = new Proxy([], {});
        JSON.parse('[null, null]', function (name, val) {
            if (name === 'other') { visitedOther = true; }
            this[1] = arrayProxy;
            return val;
        });
        return first + ':' + visitedOther;
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("true:false"));
}

#[test]
fn reviver_revoked_proxy_throws_type_error() {
    let s = r#"
        var handle = Proxy.revocable([], {});
        var returnCount = 0;
        handle.revoke();
        try {
            JSON.parse('[null, null]', function () {
                this[1] = handle.proxy;
                returnCount += 1;
            });
            return 'no-throw';
        } catch (e) {
            return (e instanceof TypeError) + ':' + returnCount;
        }
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("true:1"));
}

#[test]
fn reviver_array_length_getter_and_coercion_are_observable() {
    let s = r#"
        var uncoercible = { valueOf: function () { throw new C(); } };
        function C() {}
        var badLength = new Proxy([], {
            get: function (_, name) { if (name === 'length') { return uncoercible; } }
        });
        try {
            JSON.parse('[0,0]', function () { this[1] = badLength; });
            return 'no-throw';
        } catch (e) { return e instanceof C; }
    "#;
    assert_eq!(run_source(s).unwrap(), Value::Bool(true));
}

#[test]
fn reviver_reads_inherited_values_and_defines_own() {
    // Get walks the prototype chain; the revived result is always an own
    // data property (CreateDataProperty, never Set).
    let s = r#"
        Object.prototype.b = 3;
        var obj = JSON.parse('{"a": 1, "b": 2}', function (key, value) {
            if (key === 'a') { delete this.b; }
            return value;
        });
        var ok = obj.a === 1 && obj.hasOwnProperty('b') && obj.b === 3;
        delete Object.prototype.b;
        return ok;
    "#;
    assert_eq!(run_source(s).unwrap(), Value::Bool(true));
}

#[test]
fn reviver_failed_define_on_non_configurable_is_silent() {
    let s = r#"
        var obj = JSON.parse('{"a": 1, "b": 2}', function (key, value) {
            if (key === 'a') { Object.defineProperty(this, 'b', { configurable: false }); }
            if (key === 'b') { return 22; }
            return value;
        });
        return obj.a + ':' + obj.b;
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("1:2"));
}

#[test]
fn reviver_failed_delete_on_non_configurable_is_silent() {
    let s = r#"
        var obj = JSON.parse('{"a": 1, "b": 2}', function (key, value) {
            if (key === 'a') { Object.defineProperty(this, 'b', { configurable: false }); }
            if (key === 'b') { return undefined; }
            return value;
        });
        return obj.a + ':' + obj.hasOwnProperty('b') + ':' + obj.b;
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("1:true:2"));
}

#[test]
fn reviver_is_reentrant() {
    // A reviver may call JSON.parse again; the inner walk is independent and
    // the outer walk resumes with its own state intact.
    let s = r#"
        var log = [];
        var out = JSON.parse('{"a":1,"b":{"c":2}}', function (k, v) {
            log.push('outer:' + k);
            if (k === 'a') {
                JSON.parse('{"x":9}', function (k2, v2) {
                    log.push('inner:' + k2);
                    return v2;
                });
            }
            return v;
        });
        return log.join(',') + '|' + JSON.stringify(out);
    "#;
    assert_eq!(
        run_source(s).unwrap(),
        str_of("outer:a,inner:x,inner:,outer:c,outer:b,outer:|{\"a\":1,\"b\":{\"c\":2}}")
    );
}

#[test]
fn reviver_survives_gc_pressure_between_steps() {
    // Each reviver call allocates, so a collection can run while the walk is
    // parked: every held holder/key/value must be rebound, not collected.
    let s = r#"
        var keep = [];
        var out = JSON.parse('{"a":1,"b":[2,3],"c":{"d":4}}', function (k, v) {
            for (var i = 0; i < 40; i++) { keep.push({ pad: i, s: 'x' + i }); }
            if (keep.length > 400) { keep = []; }
            return v;
        });
        return JSON.stringify(out) + ':' + (out.b[0] === 2) + ':' + (out.c.d === 4);
    "#;
    assert_eq!(
        run_source(s).unwrap(),
        str_of("{\"a\":1,\"b\":[2,3],\"c\":{\"d\":4}}:true:true")
    );
}

#[test]
fn non_callable_reviver_is_ignored() {
    let s = r#"
        var a = JSON.parse('{"a":1}', null);
        var b = JSON.parse('{"a":1}', 42);
        var c = JSON.parse('{"a":1}', { not: 'callable' });
        return JSON.stringify(a) + '|' + JSON.stringify(b) + '|' + JSON.stringify(c);
    "#;
    assert_eq!(
        run_source(s).unwrap(),
        str_of("{\"a\":1}|{\"a\":1}|{\"a\":1}")
    );
}

#[test]
fn parse_text_tostring_is_observable() {
    let s = r#"
        var seq = [];
        var input = {
            toString: function () { seq.push('toString'); return '{"a":1}'; },
            valueOf: function () { seq.push('valueOf'); return '{"b":2}'; }
        };
        var out = JSON.parse(input);
        return seq.join(',') + '|' + JSON.stringify(out);
    "#;
    // OrdinaryToPrimitive(hint string): toString first.
    assert_eq!(run_source(s).unwrap(), str_of("toString|{\"a\":1}"));
}

#[test]
fn parse_syntax_errors_are_thrown() {
    let s = r#"
        var results = [];
        var bad = ['', '{', '{"a":}', '[1,]', '01', '+1', '{"a":1,}', 'nul', '"\\x"', '1 2', "'a'"];
        for (var i = 0; i < bad.length; i++) {
            try { JSON.parse(bad[i]); results.push('ok'); }
            catch (e) { results.push(e instanceof SyntaxError); }
        }
        return results.join(',');
    "#;
    assert_eq!(
        run_source(s).unwrap(),
        str_of("true,true,true,true,true,true,true,true,true,true,true")
    );
}

#[test]
fn parse_duplicate_keys_keep_first_position_last_value() {
    let s = r#"
        var out = JSON.parse('{"a":1,"b":2,"a":3}');
        var names = Object.getOwnPropertyNames(out).join(',');
        var proto = JSON.parse('{ "__proto__": 1, "__proto__": 2 }');
        return names + ':' + out.a + ':' + proto.__proto__ + ':' + proto.hasOwnProperty('__proto__');
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("a,b:3:2:true"));
}

#[test]
fn parse_deeply_nested_input_is_a_range_error_not_a_crash() {
    let s = r#"
        var depth = 5000;
        var text = new Array(depth + 1).join('[') + new Array(depth + 1).join(']');
        try { JSON.parse(text); return 'no-throw'; }
        catch (e) { return e instanceof RangeError; }
    "#;
    assert_eq!(run_source(s).unwrap(), Value::Bool(true));
}

#[test]
fn reviver_deeply_nested_input_is_a_range_error_not_a_crash() {
    let s = r#"
        var depth = 5000;
        var text = new Array(depth + 1).join('[') + new Array(depth + 1).join(']');
        try { JSON.parse(text, function (k, v) { return v; }); return 'no-throw'; }
        catch (e) { return e instanceof RangeError; }
    "#;
    assert_eq!(run_source(s).unwrap(), Value::Bool(true));
}

#[test]
fn parse_accepts_the_full_json_grammar() {
    let s = r#"
        var text = '{ "s": "a\\tb\\u0041", "n": -1.5e3, "z": -0, "i": 0,'
            + ' "t": true, "f": false, "nl": null, "arr": [1, "two", null],'
            + ' "obj": { "nested": { "deep": [] } }, "empty_o": {}, "empty_a": [] }';
        var out = JSON.parse(text, function (k, v) { return v; });
        return out.s.length + ':' + out.n + ':' + (1 / out.z) + ':' + out.i + ':'
            + out.t + ':' + out.f + ':' + out.nl + ':' + out.arr[1] + ':'
            + JSON.stringify(out.obj) + ':' + JSON.stringify(out.empty_o) + ':'
            + JSON.stringify(out.empty_a);
    "#;
    assert_eq!(
        run_source(s).unwrap(),
        str_of("4:-1500:-Infinity:0:true:false:null:two:{\"nested\":{\"deep\":[]}}:{}:[]")
    );
}

#[test]
fn reviver_context_source_for_nested_primitive_literals() {
    let s = r#"
        var log = [];
        JSON.parse('{"a":1,"b":[2.50,"x"],"c":{"d":true}}', function (k, v, context) {
            if (context && 'source' in context) { log.push(k + ':' + context.source); }
            return v;
        });
        return log.join('|');
    "#;
    assert_eq!(run_source(s).unwrap(), str_of("a:1|0:2.50|1:\"x\"|d:true"));
}

#[test]
fn reviver_forward_modification_is_observed_by_later_keys() {
    // The key snapshot is taken when a container is reached, so a sibling
    // reviver's mutation is visible to keys not yet walked.
    let s = r#"
        var log = [];
        var out = JSON.parse('{"p":1,"q":{}}', function (k, v) {
            log.push(k);
            if (v === 1) { this.q.added = 'barf'; }
            return this[k];
        });
        return log.join(',') + '|' + JSON.stringify(out);
    "#;
    assert_eq!(
        run_source(s).unwrap(),
        str_of("p,added,q,|{\"p\":1,\"q\":{\"added\":\"barf\"}}")
    );
}