fn main() {
    println!("cargo:rerun-if-changed=lang");
    slint_build::compile_with_config(
        "ui/app.slint",
        slint_build::CompilerConfiguration::new()
            .with_style("cupertino".into())
            // lang/<code>/LC_MESSAGES/lls-ui.po, compiled into the binary; no msgctxt, so a
            // text is translated once wherever it appears
            .with_bundled_translations("lang")
            .with_default_translation_context(slint_build::DefaultTranslationContext::None),
    )
    .expect("slint compile");
}
