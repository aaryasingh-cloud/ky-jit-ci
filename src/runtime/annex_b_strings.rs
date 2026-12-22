//! Shared Annex B CreateHTML semantic family.
pub const HTML_METHODS: &[&str] = &[
    "anchor", "big", "blink", "bold", "fixed", "fontcolor", "fontsize",
    "italics", "link", "small", "strike", "sub", "sup",
];

pub fn tag_and_attr(method:&str)->Result<(&'static str,Option<&'static str>),String>{
    Ok(match method {
            "anchor"=>("a",Some("name")),
            "big"=>("big",None),
            "blink"=>("blink",None),
            "bold"=>("b",None),
            "fixed"=>("tt",None),
            "fontcolor"=>("font",Some("color")),
            "fontsize"=>("font",Some("size")),
            "italics"=>("i",None),
            "link"=>("a",Some("href")),
            "small"=>("small",None),
            "strike"=>("strike",None),
            "sub"=>("sub",None),
            "sup"=>("sup",None),
            _=>return Err("TypeError: unknown String HTML method".into()),
    })
}
/// CreateHTML operates on ECMAScript code units, not lossy UTF-8.
pub fn create_html(method:&str,text:&[u16],attr_value:Option<&[u16]>)->Result<Vec<u16>,String>{
    let(tag,attr)=tag_and_attr(method)?;
    let mut out=Vec::new();
    out.push(60);out.extend(tag.encode_utf16());
    if let Some(attr)=attr{
        let raw=attr_value.ok_or("missing HTML attribute")?;
        out.push(32);out.extend(attr.encode_utf16());out.extend([61,34]);
        for &u in raw{if u==34{out.extend("&quot;".encode_utf16());}else{out.push(u);}}
        out.push(34);
    }
    out.push(62);out.extend_from_slice(text);out.extend([60,47]);out.extend(tag.encode_utf16());out.push(62);
    Ok(out)
}
