from pathlib import Path
p=Path("src/vm/ops_objects.rs");s=p.read_text()
anchor="pub fn builtin_fn_length(method: &str) -> Option<i32> {"
assert s.count(anchor)==1
s=s.replace(anchor,'''// Only virtual Object functions with registered arity participate here.
fn object_function_metadata(method:&str)->bool{
    (method=="Object"||method.starts_with("Object."))&&builtin_fn_length(method).is_some()
}

'''+anchor,1)
needle='''                        if method.starts_with("Reflect."){
                            if n=="name"'''
assert s.count(needle)==1
s=s.replace(needle,'''                        if method.starts_with("Reflect.")||object_function_metadata(method){
                            if n=="name"''',1)
needle='''            if method.starts_with("Reflect.") && builtin_fn_length(method).is_some() &&
                matches!(n.as_str(),"name"|"length")'''
assert s.count(needle)==1
s=s.replace(needle,'''            if ((method.starts_with("Reflect.") && builtin_fn_length(method).is_some())||object_function_metadata(method)) &&
                matches!(n.as_str(),"name"|"length")''',1)
needle='''                (method.starts_with("Reflect.") && builtin_fn_length(method).is_some()) {'''
assert s.count(needle)==1
s=s.replace(needle,'''                (method.starts_with("Reflect.") && builtin_fn_length(method).is_some()) ||object_function_metadata(method) {''',1)
p.write_text(s)
