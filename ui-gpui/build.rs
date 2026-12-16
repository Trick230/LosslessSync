// Compiles ../ui/lang/<code>/LC_MESSAGES/lls-ui.po into a static table (OUT_DIR/po.rs): one
// sorted (msgid, msgstr) slice per language, looked up by src/i18n.rs.
use std::path::PathBuf;

fn unquote(line: &str) -> Option<String> {
    let inner = line.trim().strip_prefix('"')?.strip_suffix('"')?;
    let mut out = String::new();
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some(o) => out.push(o),
            None => {}
        }
    }
    Some(out)
}

fn parse(text: &str) -> Vec<(String, String)> {
    let mut out = vec![];
    // the msgid, and the msgstr once its line is seen; both may continue on quoted lines
    let (mut id, mut cur): (Option<String>, Option<String>) = (None, None);
    let mut flush = |id: &mut Option<String>, cur: &mut Option<String>| {
        // an empty msgstr (untranslated) and the header (empty msgid) are left out: tr falls back
        if let (Some(i), Some(s)) = (id.take(), cur.take()) {
            if !i.is_empty() && !s.is_empty() {
                out.push((i, s));
            }
        }
    };
    for line in text.lines() {
        if let Some(r) = line.strip_prefix("msgid ") {
            flush(&mut id, &mut cur);
            id = unquote(r);
        } else if let Some(r) = line.strip_prefix("msgstr ") {
            cur = unquote(r);
        } else if let Some(more) = unquote(line) {
            match (cur.as_mut(), id.as_mut()) {
                (Some(s), _) => s.push_str(&more),
                (None, Some(i)) => i.push_str(&more),
                _ => {}
            }
        }
    }
    flush(&mut id, &mut cur);
    out
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let lang = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("..").join("ui").join("lang");
    println!("cargo:rerun-if-changed={}", lang.display());
    let mut dirs: Vec<_> = std::fs::read_dir(&lang).expect("ui/lang").flatten().map(|e| e.path()).collect();
    dirs.sort();
    let mut code = String::from("pub static TABLES: &[(&str, &[(&str, &str)])] = &[\n");
    for d in dirs {
        let po = d.join("LC_MESSAGES").join("lls-ui.po");
        let Ok(text) = std::fs::read_to_string(&po) else { continue };
        println!("cargo:rerun-if-changed={}", po.display());
        let mut entries = parse(&text);
        entries.sort();
        code.push_str(&format!("    ({:?}, &[\n", d.file_name().unwrap().to_string_lossy()));
        for (k, v) in entries {
            code.push_str(&format!("        ({k:?}, {v:?}),\n"));
        }
        code.push_str("    ]),\n");
    }
    code.push_str("];\n");
    std::fs::write(PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("po.rs"), code).unwrap();
}
