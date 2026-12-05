//! Guardrails for the authored Japanese Rhai book prose.

use std::fs;
use std::path::Path;

use walkdir::WalkDir;

const FORBIDDEN_TRANSLATIONESE: &[&str] = &[
    "VoiceのPopulation",
    "founder Voice",
    "founder voice",
    "live patch",
    "script cursor",
    "runtime",
    "default",
    "handle",
    "target",
    "cloud",
    "builder method",
    "constructor",
    "modifier",
    "behavior",
    "scope",
    "Report",
    "mover",
    "配置前の集団設計",
    "配置済みの集団",
    "実行中の共同体",
    "個々の声",
    "声の一生",
    "配置方法",
    "Listener Twin",
    "複数の声",
    "すべての声",
    "一つの声",
    "集団",
    "共同体",
    "協和の地形",
    "知覚地形",
    "作品例",
    "étude",
    "エチュード",
    "SQ-1",
    "PE-1",
    "PX-1",
    "ME-1",
    "PRE-1",
    "VR-1",
    "undergrowth-v2",
    "renderer-phase3",
];

const ALLOWED_BARE_ASCII_WORDS: &[&str] = &[
    // Ontology and API container nouns kept untranslated per docs/rhai_book_ja/README.md
    "PopulationSpec",
    "Population",
    "Voice",
    "Community",
    "Habitat",
    "Placement",
    "Consonance",
    "Field",
    "Landscape",
    "ListenerTwin",
    "Flora",
    "FloraSpec",
    "Rain",
    "RainSpec",
    "ModePattern",
    "Ramp",
    "Bus",
    "BusSet",
    // Product, language, tier, and evidence labels
    "Conchordal",
    "Rhai",
    "English",
    "Core",
    "Experimental",
    "Mechanism",
    "Tuning",
    "Research",
    "Controls",
    "Principle",
    "Candidate",
    "Author",
    "rule",
    "Not",
    "mechanism",
    // Units, technical acronyms, and editor/tooling proper nouns
    "Hz",
    "kHz",
    "ms",
    "dB",
    "ERB",
    "PCM",
    "WAV",
    "JSONL",
    "LSP",
    "GUI",
    "CLI",
    "DCC",
    "ADSR",
    "TOML",
    "API",
    "AR",
    "GB",
    "LBDM",
    "PPM-Decay",
    "Git",
    "VS",
    "Code",
    "Neovim",
    "Helix",
    "Emacs",
    "eglot",
    "crates",
    "io",
    "rhai-lsp",
    "ephemeral",
    // Cited authors
    "Harrison",
    "von",
    "Hippel",
    "Cambouropoulos",
    "Todd",
    "Friberg",
    "Sundberg",
    // Official English titles of the 18 curated samples in reference/samples.md
    "Single",
    "Constellation",
    "Gravity",
    "Tension",
    "Settling",
    "Bells",
    "Heartbeat",
    "Murmuration",
    "Generations",
    "Autumn",
    "Cycle",
    "Emergence",
    "and",
    "Resolution",
    "Three",
    "Windows",
    "Stone",
    "Wire",
    "Folded",
    "Air",
    "Open",
    "Court",
    "on",
    "Glass",
];

const POLITE_ENDINGS: &[&str] = &[
    "です。",
    "ます。",
    "ません。",
    "でした。",
    "ましょう。",
    "ください。",
];

#[test]
fn authored_japanese_prose_avoids_known_translationese() {
    let root = Path::new("docs/rhai_book_ja/src");
    let mut violations = Vec::new();

    for entry in WalkDir::new(root).into_iter().filter_map(Result::ok) {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("md")
            || path.ends_with("reference/api.md")
            || path.ends_with("SUMMARY.md")
        {
            continue;
        }
        let source =
            fs::read_to_string(path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
        let mut in_fence = false;
        for (index, line) in source.lines().enumerate() {
            if line.trim_start().starts_with("```") {
                in_fence = !in_fence;
                continue;
            }
            if in_fence {
                continue;
            }
            let prose = strip_inline_code_and_link_urls(line);
            for phrase in FORBIDDEN_TRANSLATIONESE {
                if prose.contains(phrase) {
                    violations.push(format!(
                        "{}:{} contains {phrase:?}: {}",
                        path.display(),
                        index + 1,
                        line.trim()
                    ));
                }
            }
            for ending in POLITE_ENDINGS {
                if prose.contains(ending) {
                    violations.push(format!(
                        "{}:{} mixes polite ending {ending:?} into plain-style book: {}",
                        path.display(),
                        index + 1,
                        line.trim()
                    ));
                }
            }
            for word in bare_ascii_words(&prose) {
                if !ALLOWED_BARE_ASCII_WORDS.contains(&word) {
                    violations.push(format!(
                        "{}:{} contains bare English word {word:?}: {}",
                        path.display(),
                        index + 1,
                        line.trim()
                    ));
                }
            }
            if contains_voice_alias(&prose) {
                violations.push(format!(
                    "{}:{} replaces Voice with the generic noun 声: {}",
                    path.display(),
                    index + 1,
                    line.trim()
                ));
            }
            if prose.contains("ephemeral") && !prose.contains("一過的な出来事（ephemeral）")
            {
                violations.push(format!(
                    "{}:{} leaves ephemeral unexplained: {}",
                    path.display(),
                    index + 1,
                    line.trim()
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "Japanese prose violates docs/rhai_book_ja/README.md:\n{}",
        violations.join("\n")
    );
}

fn contains_voice_alias(prose: &str) -> bool {
    prose.match_indices('声').any(|(index, _)| {
        let previous = prose[..index].chars().next_back();
        let next = prose[index + '声'.len_utf8()..].chars().next();
        !matches!(previous, Some('和' | '音' | '歌'))
            && matches!(
                next,
                None | Some('が' | 'は' | 'を' | 'の' | 'へ' | 'に' | 'と' | 'で' | '、' | '。')
            )
    })
}

fn strip_inline_code_and_link_urls(line: &str) -> String {
    let mut no_code = String::with_capacity(line.len());
    let mut in_code = false;
    for part in line.split('`') {
        if !in_code {
            no_code.push_str(part);
        }
        in_code = !in_code;
    }
    let mut out = String::with_capacity(no_code.len());
    let mut rest = no_code.as_str();
    while let Some(open) = rest.find("](") {
        out.push_str(&rest[..open + 1]);
        let after = &rest[open + 2..];
        if let Some(close) = after.find(')') {
            rest = &after[close + 1..];
        } else {
            out.push_str("](");
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn bare_ascii_words(prose: &str) -> Vec<&str> {
    let bytes = prose.as_bytes();
    let mut words = Vec::new();
    let mut idx = 0;
    while idx < bytes.len() {
        if bytes[idx].is_ascii_alphabetic() {
            let start = idx;
            idx += 1;
            while idx < bytes.len()
                && (bytes[idx].is_ascii_alphanumeric() || matches!(bytes[idx], b'-' | b'_'))
            {
                idx += 1;
            }
            let word = &prose[start..idx];
            if word.len() > 1 {
                words.push(word);
            }
        } else {
            idx += 1;
        }
    }
    words
}
