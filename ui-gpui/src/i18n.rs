// Translations: the .po files of ui/lang compiled in by build.rs. Texts are the English
// originals; a text a language lacks (or English itself) falls back to the original.
use std::sync::atomic::{AtomicUsize, Ordering};

include!(concat!(env!("OUT_DIR"), "/po.rs"));

/// The window's languages: the folder in ui/lang ("en": the texts in the code) and its own name.
/// English is the default whatever the system's language; the choice is saved.
pub const LANGUAGES: [(&str, &str); 24] = [
    ("en", "English"), ("id", "Bahasa Indonesia"), ("cs", "Čeština"), ("de", "Deutsch"),
    ("es", "Español"), ("fr", "Français"), ("it", "Italiano"), ("hu", "Magyar"),
    ("nl", "Nederlands"), ("pl", "Polski"), ("pt_BR", "Português (Brasil)"),
    ("pt_PT", "Português (Portugal)"), ("ro", "Română"), ("sv", "Svenska"),
    ("vi", "Tiếng Việt"), ("tr", "Türkçe"), ("el", "Ελληνικά"), ("ru", "Русский"),
    ("uk", "Українська"), ("ar", "العربية"), ("hi", "हिन्दी"), ("ja", "日本語"),
    ("ko", "한국어"), ("zh_CN", "简体中文"),
];

static CURRENT: AtomicUsize = AtomicUsize::new(0);

/// The language code of index `i` (clamped).
pub fn code(i: i32) -> &'static str {
    LANGUAGES[i.clamp(0, LANGUAGES.len() as i32 - 1) as usize].0
}

/// Switches the language; the window re-renders to show it.
pub fn set_language(i: i32) {
    CURRENT.store(i.clamp(0, LANGUAGES.len() as i32 - 1) as usize, Ordering::Relaxed);
}

pub fn language() -> i32 {
    CURRENT.load(Ordering::Relaxed) as i32
}

/// `text` in `code`'s language, else `text` itself.
pub fn lookup(code: &str, text: &'static str) -> &'static str {
    TABLES
        .iter()
        .find(|(c, _)| *c == code)
        .and_then(|(_, t)| t.binary_search_by(|(k, _)| (*k).cmp(text)).ok().map(|i| t[i].1))
        .unwrap_or(text)
}

/// `text` (English) in the current language.
pub fn tr(text: &'static str) -> &'static str {
    lookup(code(language()), text)
}

/// One family for the whole window (elsewhere the system default). Segoe UI (Variable Text when
/// installed) has no Chinese, and the fallback would pick a Japanese font that lacks the
/// simplified characters.
pub fn ui_font(code: &str) -> Option<&'static str> {
    if !cfg!(windows) {
        return None;
    }
    if code == "zh_CN" {
        return Some("Microsoft YaHei UI");
    }
    let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".into());
    if std::path::Path::new(&windir).join("Fonts").join("SegUIVar.ttf").exists() {
        Some("Segoe UI Variable Text")
    } else {
        Some("Segoe UI")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_and_unknown_texts_fall_back() {
        assert_eq!(lookup("en", "Silence"), "Silence");
        let unknown = "Not in any file";
        assert_eq!(lookup("pt_PT", unknown), unknown);
        assert_eq!(lookup("xx", "Silence"), "Silence");
    }

    #[test]
    fn translations_are_found() {
        assert_eq!(lookup("pt_PT", "Silence"), "Silêncio");
        assert_eq!(lookup("zh_CN", "Silence"), "静音");
        assert_ne!(lookup("de", "Deep check"), "Deep check");
    }

    #[test]
    fn every_language_has_a_table() {
        for (code, _) in &LANGUAGES[1..] {
            assert!(TABLES.iter().any(|(c, t)| c == code && t.len() > 50), "{code}");
        }
        assert_eq!(TABLES.len(), LANGUAGES.len() - 1);
    }

    #[test]
    fn the_current_language_is_switchable() {
        set_language(11);
        assert_eq!(code(language()), "pt_PT");
        assert_eq!(tr("Silence"), lookup("pt_PT", "Silence"));
        set_language(999);
        assert_eq!(code(language()), "zh_CN");
        set_language(0);
        assert_eq!(tr("Silence"), "Silence");
    }
}
