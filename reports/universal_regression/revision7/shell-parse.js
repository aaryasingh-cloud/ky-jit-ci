// Parser API only. No eval, linking, or guest execution.
var manifest = JSON.parse(read("@MANIFEST@"));
for (var i=0;i<manifest.length;i++) {
    var c=manifest[i], row={id:c.id,status:"inconclusive"};
    try {
        var source=read(c.path);
        try {
            if ("@ENGINE@"==="sm") {
                if(c.goal==="module")parseModule(source);else parse(source);
            } else {
                if(c.goal==="module")checkModuleSyntax(source);else checkSyntax(c.path);
            }
            row.status="accepted";
        } catch(e) {
            var desc=String(e);
            row.diagnostic=desc.slice(0,400);
            if(e && e.name==="SyntaxError" || /^SyntaxError:/.test(desc))row.status="rejected";
        }
    } catch(e) {row.diagnostic=String(e).slice(0,400);}
    print(JSON.stringify(row));
}
