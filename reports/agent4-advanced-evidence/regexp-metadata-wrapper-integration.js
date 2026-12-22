function check(v){if(!v)throw new Error("RegExp metadata and wrapper");}
const f=RegExp.prototype.exec;
check(f.hasOwnProperty("length")&&f.length===1&&!f.propertyIsEnumerable("length"));
const d=Object.getOwnPropertyDescriptor(f,"name");check(d.value==="exec"&&!d.writable&&!d.enumerable&&d.configurable);
check(!Reflect.set(f,"name","bad"));check(delete f.name&&!f.hasOwnProperty("name"));Object.defineProperty(f,"name",d);check(f.name==="exec");
check(/2|12/.exec(new Number(1.012))[0]==="12");
check(/AL|se/.exec(new Boolean)[0]==="se");
check(/123/.exec(new String("123"))[0]==="123");
check(/abc/.exec(new Object("abc"))[0]==="abc");
print("AGENT4_REGEXP_METADATA_WRAPPER_OK");
