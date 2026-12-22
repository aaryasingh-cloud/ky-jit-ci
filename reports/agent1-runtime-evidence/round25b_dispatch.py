from pathlib import Path
p=Path("src/vm/ops_classes.rs");s=p.read_text()
needle='Value::BuiltinMethod{ref method,..} if method.starts_with("Reflect.")=>{'
assert s.count(needle)==1
s=s.replace(needle,'Value::BuiltinMethod{ref method,..} if method.starts_with("Reflect.")||method.starts_with("Object.")||method=="Object"=>{',1)
p.write_text(s)
p=Path("src/vm/interpreter.rs");s=p.read_text()
needle='| "String.valueOf" | "Number.valueOf" | "Boolean.valueOf"'
assert s.count(needle)==1
s=s.replace(needle,needle+' | "Symbol.valueOf" | "Symbol.toPrimitive"',1)
# Spread member calls must also preserve the actual this value for native methods.
needle='''                            Value::BuiltinMethod { receiver, method } => {
                                match self.call_builtin(module, &method, *receiver, argv)? {'''
assert s.count(needle)==1
s=s.replace(needle,'''                            Value::BuiltinMethod { receiver, method } => {
                                let recv=if matches!(method.as_str(),"Symbol.valueOf"|"Symbol.toPrimitive"){o.clone()}else{*receiver};
                                match self.call_builtin(module, &method, recv, argv)? {''',1)
p.write_text(s)
