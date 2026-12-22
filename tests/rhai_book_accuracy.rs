//! Regression checks for factual errors previously found in the Rhai books.

use std::fs;
use std::path::Path;

#[path = "support/test_output_directory.rs"]
mod test_output_directory;

use clap::Parser;
use conchordal::cli::Args;
use walkdir::WalkDir;

#[test]
fn books_do_not_restore_known_stale_claims() {
    let forbidden = [
        ("split into three tiers", "the scripting API has four tiers"),
        ("スクリプティング面は三層", "スクリプティングAPIは四層"),
        (
            "`conchordal.toml`",
            "the default config file is config.toml",
        ),
        (
            "max_exploration_bonus",
            "the DCC key is max_temperature_bonus",
        ),
        (
            "resolvability_level",
            "the listener_state key is nearby_improvement_level",
        ),
        (
            "tension_level",
            "the listener_state key is static_pull_level",
        ),
        (
            "Respawn at random locations",
            "respawn_random is scene-weighted",
        ),
        (
            "Modes sampled from the live landscape",
            "landscape mode selection is deterministic",
        ),
        (
            "0 targets the strongest consonance",
            "tension(0) leaves ordinary placement unchanged",
        ),
        ("Étude", "the collection is a set of samples, not works"),
        ("étude", "the collection is a set of samples, not works"),
        ("作品例", "サンプルは音楽作品として位置づけない"),
        (
            "The Life of a Voice",
            "the chapter explains the Voice and Population object model",
        ),
        ("Voiceの一生", "章はVoiceとPopulationの仕組みを説明する"),
        (
            "The Ecological Loop",
            "the chapter explains concrete Voice-Landscape feedback",
        ),
        ("生態学的ループ", "章はVoiceとLandscapeのfeedbackを説明する"),
        (
            "# Voice and Population",
            "the heading must state the Population identity concept",
        ),
        (
            "# VoiceとPopulation",
            "見出しはPopulationの同一性というconceptを示す",
        ),
        (
            "# Voice–Landscape Feedback",
            "the heading must state both directions of the feedback concept",
        ),
        (
            "# VoiceとLandscapeのフィードバック",
            "見出しはfeedbackの両方向を示す",
        ),
        (
            "Observing a Performance",
            "the tutorial chapter covers the complete performance workflow",
        ),
        (
            "演奏を観察する",
            "章は観察だけでなく演奏の実行、記録、再現を扱う",
        ),
        (
            "open-loop",
            "state directly what the scenario does and does not determine",
        ),
        (
            "開いた制御系",
            "scenarioが決めるものと実行時に決まるものを直接説明する",
        ),
        (
            "composing loop",
            "describe the concrete run, inspect, and revise procedure",
        ),
    ];

    let mut violations = Vec::new();
    for root in ["docs/rhai_book/src", "docs/rhai_book_ja/src"] {
        for entry in WalkDir::new(root).into_iter().filter_map(Result::ok) {
            let path = entry.path();
            if path.extension().and_then(|value| value.to_str()) != Some("md") {
                continue;
            }
            let source = fs::read_to_string(path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            for (stale, correction) in forbidden {
                if source.contains(stale) {
                    violations.push(format!(
                        "{} contains {stale:?}; {correction}",
                        path.display()
                    ));
                }
            }
        }
    }

    assert!(
        violations.is_empty(),
        "stale factual claims returned:\n{}",
        violations.join("\n")
    );
}

#[test]
fn routing_chapters_name_the_runtime_dcc_keys() {
    for path in [
        Path::new("docs/rhai_book/src/concepts/routing.md"),
        Path::new("docs/rhai_book_ja/src/concepts/routing.md"),
    ] {
        let source = fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        assert!(source.contains("[dcc]"), "{} omits [dcc]", path.display());
        assert!(
            source.contains("coupling_strength") && source.contains("max_temperature_bonus"),
            "{} does not document both DCC runtime keys",
            path.display()
        );
    }
}

#[test]
fn concept_headings_name_the_term_and_explain_it() {
    for (path, expected_heading) in [
        (
            Path::new("docs/rhai_book/src/concepts/voice_life.md"),
            "# Population — Voices with Identity",
        ),
        (
            Path::new("docs/rhai_book/src/concepts/ecological_loop.md"),
            "# Voice and Landscape — Sound–Environment Feedback",
        ),
        (
            Path::new("docs/rhai_book/src/concepts/consonance.md"),
            "# Consonance Field — A Terrain for Evaluating Pitch",
        ),
        (
            Path::new("docs/rhai_book_ja/src/concepts/voice_life.md"),
            "# Population — 同一性を持つVoice群",
        ),
        (
            Path::new("docs/rhai_book_ja/src/concepts/ecological_loop.md"),
            "# VoiceとLandscape — 音と環境のフィードバック",
        ),
        (
            Path::new("docs/rhai_book_ja/src/concepts/consonance.md"),
            "# Consonance Field — 音高を評価する地形",
        ),
    ] {
        let source = fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        assert_eq!(
            source.lines().next(),
            Some(expected_heading),
            "{} has an unclear concept heading",
            path.display()
        );
    }
}

#[test]
fn performance_chapter_teaches_execution_and_replay_before_reports() {
    for (path, performance_heading, replay_heading, report_heading) in [
        (
            Path::new("docs/rhai_book/src/tutorial/observing.md"),
            "## Performing with the GUI",
            "## Replaying a performance",
            "## Reports",
        ),
        (
            Path::new("docs/rhai_book_ja/src/tutorial/observing.md"),
            "## GUIで演奏する",
            "## 演奏を再現する",
            "## レポート",
        ),
    ] {
        let source = fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let performance = source
            .find(performance_heading)
            .unwrap_or_else(|| panic!("{} omits {performance_heading:?}", path.display()));
        let replay = source
            .find(replay_heading)
            .unwrap_or_else(|| panic!("{} omits {replay_heading:?}", path.display()));
        let report = source
            .find(report_heading)
            .unwrap_or_else(|| panic!("{} omits {report_heading:?}", path.display()));
        assert!(
            performance < replay && replay < report,
            "{} must explain performance and replay before reports",
            path.display()
        );
    }

    let wait = Args::try_parse_from([
        "conchordal",
        "samples/05_generations.rhai",
        "--wait-user-start",
        "--wait-user-exit=false",
    ])
    .expect("parse documented cued GUI command");
    assert_eq!(wait.wait_user_start, Some(true));
    assert_eq!(wait.wait_user_exit, Some(false));

    let silent = Args::try_parse_from([
        "conchordal",
        "samples/05_generations.rhai",
        "--nogui",
        "--play=false",
        "--report",
        "run.jsonl",
    ])
    .expect("parse documented silent report command");
    assert!(silent.nogui);
    assert!(!silent.play);
    assert_eq!(silent.report.as_deref(), Some("run.jsonl"));
}

#[test]
fn performance_chapters_document_every_record_of_a_report() {
    use std::process::Command;
    let dir = std::env::temp_dir().join(format!("conchordal-book-report-{}", std::process::id()));
    let _output = test_output_directory::TestOutputDirectory::new(dir.clone());
    fs::write(dir.join("config.toml"), "").unwrap();
    let script = dir.join("records.rhai");
    fs::write(
        &script,
        r#"harmonic_rhythm(1);
section("all inhabitants", || {
    place(sine().sustain().seek_consonance().reattack_above(0), at(220));
    place(harmonic().flow().endurance(0.4).respawn_random(), at(330).count(2));
    place(flora().respond_to_onsets(4), random(200, 800));
    place(rain().rate(20), random(300, 2000));
    wait(2);
});
"#,
    )
    .unwrap();
    let report = dir.join("records.jsonl");
    let output = Command::new(env!("CARGO_BIN_EXE_conchordal"))
        .args(["--nogui", "--play=false", "--config"])
        .arg(dir.join("config.toml"))
        .arg("--report")
        .arg(&report)
        .arg(&script)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let types: std::collections::BTreeSet<String> = fs::read_to_string(&report)
        .unwrap()
        .lines()
        .map(|line| {
            let record: serde_json::Value = serde_json::from_str(line).unwrap();
            record["type"].as_str().unwrap().to_owned()
        })
        .collect();
    assert!(types.contains("rain_impact") && types.contains("participation_outcome"));
    for path in [
        "docs/rhai_book/src/tutorial/observing.md",
        "docs/rhai_book_ja/src/tutorial/observing.md",
    ] {
        let source = fs::read_to_string(path).unwrap();
        let missing: Vec<_> = types
            .iter()
            .filter(|name| !source.contains(&format!("`{name}`")))
            .collect();
        assert!(
            missing.is_empty(),
            "{path} omits report records {missing:?}"
        );
    }
}

// Both books also document words registered only by research builds.
#[cfg(feature = "research")]
#[test]
fn prose_and_registry_details_only_name_registered_rhai_calls() {
    use conchordal::scripting::defs_gen;
    use std::collections::BTreeSet;

    let reference = defs_gen::render_reference_md();
    let known: BTreeSet<_> = reference
        .lines()
        .filter_map(|line| {
            line.strip_prefix("#### `")
                .and_then(|line| line.strip_suffix('`'))
        })
        .collect();
    let mut sources = vec![("registry details".to_string(), reference.clone())];
    for root in ["docs/rhai_book/src", "docs/rhai_book_ja/src"] {
        for entry in WalkDir::new(root).into_iter().filter_map(Result::ok) {
            let path = entry.path();
            if path.extension().and_then(|value| value.to_str()) == Some("md")
                && !path.ends_with("reference/api.md")
            {
                sources.push((
                    path.display().to_string(),
                    fs::read_to_string(path).unwrap(),
                ));
            }
        }
    }
    let mut violations = Vec::new();
    for (path, source) in sources {
        let mut fence: Option<&str> = None;
        for (index, line) in source.lines().enumerate() {
            if let Some(info) = line.trim_start().strip_prefix("```") {
                fence = if fence.is_some() {
                    None
                } else {
                    Some(info.trim())
                };
                continue;
            }
            if fence.is_some_and(|info| !matches!(info, "rhai" | "rhai,ignore" | "rhai,research")) {
                continue;
            }
            let bytes = line.as_bytes();
            for (offset, character) in line.char_indices() {
                if character != '(' {
                    continue;
                }
                let mut start = offset;
                while start > 0
                    && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_')
                {
                    start -= 1;
                }
                let name = &line[start..offset];
                // In prose, AR(1) denotes a statistical model rather than a Rhai call.
                let model_notation =
                    name == "AR" && fence.is_none() && line[offset..].starts_with("(1)");
                if name.is_empty()
                    || known.contains(name)
                    || model_notation
                    || name == "cos"
                    || name == "Voice"
                    || (start > 0 && bytes[start - 1] == b'*')
                {
                    continue;
                }
                violations.push(format!("{path}:{}: unregistered {name}()", index + 1));
            }
        }
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn compile_only_prints_positioned_warnings_and_one_error_location() {
    use std::process::Command;
    let dir = std::env::temp_dir().join(format!("conchordal-q5-rhai-cli-{}", std::process::id()));
    let _output = test_output_directory::TestOutputDirectory::new(dir.clone());
    fs::write(dir.join("config.toml"), "").unwrap();
    let script = dir.join("warnings.rhai");
    fs::write(
        &script,
        "place(harmonic().tie(0.5), at(220));\nwait(0.01);\n",
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_conchordal"))
        .args([script.to_str().unwrap(), "--compile-only", "--config"])
        .arg(dir.join("config.toml"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    assert!(diagnostics.contains("Warnings: 1"), "{diagnostics}");
    assert!(
        diagnostics.contains("tie() ignored")
            && diagnostics.contains(&format!("{}:1:", script.display())),
        "{diagnostics}"
    );
    fs::write(&script, "\nharmonic().pitch_core(\"hill\");\n").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_conchordal"))
        .args([script.to_str().unwrap(), "--compile-only", "--config"])
        .arg(dir.join("config.toml"))
        .output()
        .unwrap();
    assert!(!output.status.success());
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        diagnostics.matches(script.to_str().unwrap()).count(),
        1,
        "{diagnostics}"
    );
    assert!(
        diagnostics.contains(&format!("{}:2:12: ", script.display()))
            && !diagnostics.contains("line 2"),
        "{diagnostics}"
    );
    assert!(!String::from_utf8_lossy(&output.stdout).contains("Debug script error"));
}
