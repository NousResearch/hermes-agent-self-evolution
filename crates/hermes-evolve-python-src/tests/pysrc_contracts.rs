//! Integration tests for Python source scanning and analysis contracts.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::cast_possible_truncation
)]

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use hermes_evolve_python_src::PySrcError;
use hermes_evolve_python_src::analysis::{CallRole, neighbors, sites};
use hermes_evolve_python_src::lexer::{BlockKind, StrLiteral, Token, TokenKind, scan, scan_blocks};
use hermes_evolve_python_src::source::{
    MAX_SOURCE_BYTES, extract_text, extract_text_from_source, functions, module_symbols,
    normalized_hash, normalized_source, read_source, symbol_span,
};

/// Collect the string literals of a token stream in order.
fn string_literals(tokens: &[Token]) -> Vec<&StrLiteral> {
    tokens
        .iter()
        .filter_map(|token| {
            if let TokenKind::Str(literal) = &token.kind {
                Some(literal)
            } else {
                None
            }
        })
        .collect()
}

/// List the fixture files used for scanning stress and parity checks.
fn bridge_example_paths() -> Vec<PathBuf> {
    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/code/bridge_examples");
    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && matches!(
                    path.extension().and_then(std::ffi::OsStr::to_str),
                    Some("fixture" | "tactics")
                )
        })
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "bridge example fixtures are missing");
    paths
}

#[test]
fn string_literals_decode_triples_raw_escapes_and_fields() {
    let source = concat!(
        "TRIPLE = \"\"\"line one\nline two\"\"\"\n",
        "RAW = r'\\d+\\s'\n",
        "ESC = \"a\\tb\\u0041\\x42\\n\"\n",
        "CONCAT = \"Find \" \"things.\"\n",
        "COMMENTED = 1  # don't \"quote\" me\n",
        "BYTES = b'xy'\n",
        "FSTR = f'v={value!r:>{width}} end'\n",
    );
    let tokens = scan(source);
    assert_eq!(tokens, scan(source));
    let literals = string_literals(&tokens);
    assert_eq!(literals.len(), 7);
    assert_eq!(literals[0].value, "line one\nline two");
    assert!(literals[0].triple);
    assert_eq!(literals[1].value, r"\d+\s");
    assert!(literals[1].raw);
    assert_eq!(literals[2].value, "a\tbAB\n");
    assert_eq!(literals[3].value, "Find ");
    assert_eq!(literals[4].value, "things.");
    assert_eq!(literals[5].value, "xy");
    assert!(literals[5].bytes);
    let formatted = literals[6];
    assert!(formatted.f_string);
    assert!(formatted.value.starts_with("v="));
    assert!(formatted.value.ends_with(" end"));
    assert_eq!(formatted.fields.len(), 2);
    assert!(matches!(
        formatted.fields[0][0].kind,
        TokenKind::Name(ref name) if name == "value"
    ));
    assert!(matches!(
        formatted.fields[1][0].kind,
        TokenKind::Name(ref name) if name == "width"
    ));
    assert!(tokens.iter().any(|token| matches!(
        &token.kind,
        TokenKind::Comment(text) if text.contains("quote")
    )));
}

#[test]
fn unterminated_strings_and_lone_quotes_never_panic() {
    for source in [
        "OPEN = '''never closed\n",
        "RAW = r\"oops \\\n",
        "F = f'{unclosed'\n",
        "\"\"\"\"\"",
        "''''''",
        "x = '\"\"'",
    ] {
        let tokens = scan(source);
        assert_eq!(tokens, scan(source));
    }
}

#[test]
fn blocks_report_def_class_and_async_spans() {
    let source = concat!(
        "def outer(a: int) -> int:\n",
        "    def inner():\n",
        "        return 1\n",
        "    return inner()\n",
        "\n",
        "async def fetch(item):\n",
        "    await process(item)\n",
        "\n",
        "class Handler:\n",
        "    def run(self):\n",
        "        return fetch(self.item)\n",
        "\n",
        "def oneline(): return 42\n",
    );
    let blocks = scan_blocks(source);
    let summary: Vec<(&str, BlockKind, usize)> = blocks
        .iter()
        .map(|block| (block.name.as_str(), block.kind, block.line))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("outer", BlockKind::Function, 1),
            ("inner", BlockKind::Function, 2),
            ("fetch", BlockKind::AsyncFunction, 6),
            ("Handler", BlockKind::Class, 9),
            ("run", BlockKind::Function, 10),
            ("oneline", BlockKind::Function, 13),
        ]
    );
    let outer = &blocks[0];
    assert!(
        source
            .get(outer.body.start..outer.body.end)
            .unwrap_or("")
            .contains("inner")
    );
    let oneline = &blocks[5];
    assert_eq!(
        source
            .get(oneline.body.start..oneline.body.end)
            .unwrap_or(""),
        "return 42"
    );
    assert!(scan("").is_empty());
    assert!(scan("   \n\n\t\n").is_empty());
}

#[test]
fn bridge_examples_scan_and_hash_deterministically() {
    for path in bridge_example_paths() {
        let bytes = fs::read(&path).unwrap();
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let tokens = scan(&text);
        assert_eq!(tokens, scan(&text));
        let blocks = scan_blocks(&text);
        if text.contains("def ") {
            assert!(!blocks.is_empty());
        }
        let _ = module_symbols(&text);
        let digest = normalized_hash(&text);
        assert_eq!(digest.len(), 64);
        assert_eq!(digest, normalized_hash(&text));
    }
    let clamp = fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/code/bridge_examples")
            .join("clamp_ref.fixture"),
    )
    .unwrap();
    let defs = functions(&clamp);
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "clamp");
    assert_eq!(defs[0].line, 1);
    assert!(!defs[0].is_async);
    assert!(
        clamp
            .get(defs[0].body.start..defs[0].body.end)
            .unwrap_or("")
            .contains("min")
    );
}

#[test]
fn extract_text_matches_reference_semantics() {
    let source = concat!(
        "X_SCHEMA = {\"name\": \"x\", \"function\": {\"description\": \"Find \" \"things.\", \"parameters\": {}}}\n",
        "GUIDE: str = \"\"\"Be brief.\"\"\"\n",
        "BAD = {\"description\": f\"{1}\"}\n",
    );
    assert_eq!(
        extract_text_from_source(source, "tool.py", "X_SCHEMA").unwrap(),
        "Find things."
    );
    assert_eq!(
        extract_text_from_source(source, "tool.py", "GUIDE").unwrap(),
        "Be brief."
    );
    let bad = extract_text_from_source(source, "tool.py", "BAD");
    assert!(matches!(
        bad,
        Err(PySrcError::Source(ref message)) if message.contains("neither a string constant nor a schema")
    ));
    let missing = extract_text_from_source(source, "tool.py", "MISSING");
    assert!(matches!(
        missing,
        Err(PySrcError::Source(ref message)) if message.contains("not found at module level")
    ));
    let symbols = module_symbols(source);
    assert_eq!(
        symbols
            .iter()
            .map(|entry| (entry.name.as_str(), entry.annotated))
            .collect::<Vec<_>>(),
        vec![("X_SCHEMA", false), ("GUIDE", true), ("BAD", false)]
    );
    assert!(symbol_span(source, "GUIDE").is_some());
    assert!(symbol_span(source, "NOPE").is_none());
}

#[test]
fn extract_text_reads_files_and_rejects_invalid_utf8() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tool.py");
    fs::write(
        &path,
        "S_SCHEMA = {\"description\": \"Ripgrep search, use instead of `rg` in terminal.\"}\n",
    )
    .unwrap();
    assert_eq!(
        extract_text(&path, "S_SCHEMA").unwrap(),
        "Ripgrep search, use instead of `rg` in terminal."
    );
    assert!(extract_text(&path, "NOPE").is_err());
    fs::write(&path, b"X = \"\xff\xfe\"\n").unwrap();
    assert!(matches!(
        read_source(&path),
        Err(PySrcError::InvalidUtf8(_))
    ));
}

#[test]
fn normalized_source_folds_line_ends_and_trailing_whitespace() {
    assert_eq!(normalized_source("a \r\nb\t\n\n\n"), "a\nb\n");
    assert_eq!(normalized_source("  x  "), "  x\n");
    assert_eq!(normalized_source(""), "");
    assert_eq!(normalized_hash("a\r\nb").len(), 64);
    assert_ne!(normalized_hash("a\nb"), normalized_hash("a b"));
}

#[test]
fn consumer_sites_match_reference() {
    let source = "from package.refs import encode as fmt\n\
                  def save(p):\n    return f'@image:{fmt(p)}'\n\
                  def read(paths):\n    return any(fmt(p) != token for p, token in paths)\n";
    let found = sites(source, "package.refs", "encode");
    assert_eq!(found.len(), 2);
    assert_eq!(
        (found[0].line, found[0].owner.as_str(), found[0].role),
        (3, "save", CallRole::Interpolation)
    );
    assert_eq!(
        (found[1].line, found[1].owner.as_str(), found[1].role),
        (5, "read", CallRole::Comparison)
    );
    assert!(sites(source, "another.module", "encode").is_empty());
}

#[test]
fn consumer_sites_follow_scope_local_bindings() {
    let source = concat!(
        "from pkg import tool\n",
        "def a():\n",
        "    return tool(1)\n",
        "def b():\n",
        "    from pkg import tool as t\n",
        "    return t(2) + tool(3)\n",
    );
    let found = sites(source, "pkg", "tool");
    assert_eq!(
        found
            .iter()
            .map(|site| (site.line, site.owner.as_str(), site.role))
            .collect::<Vec<_>>(),
        vec![
            (3, "a", CallRole::Other),
            (6, "b", CallRole::Other),
            (6, "b", CallRole::Other),
        ]
    );
}

#[test]
fn string_neighbors_match_reference() {
    let old = "def f(s): return s";
    let new = "def f(s): return s.rstrip(' ')";
    let seed = "first\nsecond";
    let rows = neighbors(old, new, seed, 100).unwrap();
    assert!(rows.contains(&"first \nsecond".to_owned()));
    assert!(rows.contains(&"first\r\nsecond".to_owned()));
    assert!(!rows.contains(&seed.to_owned()));
    assert_eq!(rows.len(), rows.iter().collect::<HashSet<_>>().len());
    assert_eq!(neighbors(old, new, seed, 3).unwrap(), rows[..3].to_vec());
    assert!(
        neighbors(new, &format!("{new}\n# whitespace"), seed, 10)
            .unwrap()
            .is_empty()
    );

    let regex_rows = neighbors("", "rx = re.compile(r'\\s+')", "a | b", 100).unwrap();
    assert!(regex_rows.contains(&"a\t|\tb".to_owned()));
    assert!(regex_rows.contains(&"a\t| b".to_owned()));
    assert!(neighbors("", "x = 1", "a | b", 10).unwrap().is_empty());
    for change in ["x == '\\n'", "s.startswith('\\r\\n')"] {
        assert_eq!(
            neighbors("", change, "a | b", 1).unwrap(),
            regex_rows[..1].to_vec()
        );
    }
    assert!(matches!(
        neighbors(old, new, seed, 0),
        Err(PySrcError::Source(ref message)) if message == "expected a positive input limit"
    ));
}

/// Deterministic splitmix64 stream for pseudo-random slicing.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Build the corpus scanned by the stress pass.
fn stress_corpus() -> Vec<String> {
    let mut texts = vec![
        "def f(x): return f'{x!r:>{x}}' # 'quote'\n".to_owned(),
        "S = {'description': 'a\\tb', 'function': {'description': 'x'}}\n".to_owned(),
        "'''unterminated\n".to_owned(),
        "r\"oops \\\n".to_owned(),
        "f'{a}{f'{b}'}'\n".to_owned(),
        "\u{feff}def f():\n\tx = \"y\"\n".to_owned(),
        "if x in ' ':\n    pass\n".to_owned(),
        "A = ('one'\n     'two')\nB: str = A\n".to_owned(),
    ];
    for path in bridge_example_paths() {
        if let Ok(bytes) = fs::read(&path) {
            texts.push(String::from_utf8_lossy(&bytes).into_owned());
        }
    }
    texts
}

#[test]
fn pseudo_random_byte_slices_scan_deterministically_without_panics() {
    let corpus = stress_corpus();
    let picks: Vec<(usize, usize, usize)> = {
        let mut rng = SplitMix64(0x5EED);
        (0..300)
            .map(|_| {
                let which = (rng.next() % corpus.len() as u64) as usize;
                let len = corpus[which].len() as u64;
                let start = rng.next() % (len + 1);
                let end = start + (rng.next() % (len - start + 1));
                (which, start as usize, end as usize)
            })
            .collect()
    };
    let run_pass = || -> Vec<String> {
        let mut digests = Vec::new();
        for &(which, start, end) in &picks {
            let text = &corpus[which];
            let sliced = String::from_utf8_lossy(&text.as_bytes()[start..end]).into_owned();
            let tokens = scan(&sliced);
            assert_eq!(tokens, scan(&sliced));
            let blocks = scan_blocks(&sliced);
            let defs = functions(&sliced);
            assert!(defs.len() <= blocks.len());
            let _ = module_symbols(&sliced);
            let _ = sites(&sliced, "some.module", "target");
            let _ = neighbors(&sliced, "", "seed text", 4);
            assert!(extract_text_from_source(&sliced, "t.py", "X").is_err());
            digests.push(normalized_hash(&sliced));
        }
        digests
    };
    assert_eq!(run_pass(), run_pass());
}

#[test]
fn pseudo_random_char_slices_scan_deterministically() {
    let corpus = stress_corpus();
    let mut rng = SplitMix64(0x00C0_FFEE);
    for _ in 0..200 {
        let text = &corpus[(rng.next() % corpus.len() as u64) as usize];
        let characters: Vec<char> = text.chars().collect();
        let len = characters.len() as u64;
        let start = rng.next() % (len + 1);
        let end = start + (rng.next() % (len - start + 1));
        let sliced: String = characters[start as usize..end as usize].iter().collect();
        assert_eq!(scan(&sliced), scan(&sliced));
        let _ = scan_blocks(&sliced);
        let _ = sites(&sliced, "m", "s");
        assert_eq!(normalized_hash(&sliced), normalized_hash(&sliced));
    }
}

#[test]
fn neighbors_stop_lazily_for_large_seeds() {
    let seed = "a ".repeat(20_000);
    let rows = neighbors("", "s.rstrip(' ')", &seed, 2).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], "a\t".repeat(20_000));
    assert_eq!(rows[1], "a".repeat(20_000));
    assert!(rows.iter().all(|row| row.as_str() != seed.as_str()));
}

#[test]
fn deeply_nested_fstrings_and_parens_do_not_overflow() {
    let nested = "{f\"".repeat(300);
    assert_eq!(scan(&nested), scan(&nested));
    let open_braces = "{".repeat(500);
    assert!(!scan(&open_braces).is_empty());
    let deep_fields = format!("f\"{}\"", "{".repeat(500));
    assert_eq!(scan(&deep_fields), scan(&deep_fields));
    let format_nesting = format!("f\"{{x:{}{}\"", "{x:".repeat(200), "}".repeat(201));
    assert_eq!(scan(&format_nesting), scan(&format_nesting));
    let parens = format!("X = {}'x'{}", "(".repeat(5000), ")".repeat(5000));
    assert_eq!(extract_text_from_source(&parens, "t.py", "X").unwrap(), "x");
}

#[test]
fn read_source_rejects_files_over_the_size_cap() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("huge.py");
    fs::File::create(&path)
        .unwrap()
        .set_len(MAX_SOURCE_BYTES + 1)
        .unwrap();
    assert!(matches!(
        read_source(&path),
        Err(PySrcError::Source(ref message)) if message.contains("maximum source size")
    ));
}

#[test]
fn inline_suite_assignments_are_not_module_symbols() {
    let hidden = "def f(): pass; X = 'inside'\n";
    assert!(module_symbols(hidden).is_empty());
    assert!(matches!(
        extract_text_from_source(hidden, "t.py", "X"),
        Err(PySrcError::Source(ref message)) if message.contains("not found at module level")
    ));

    let visible = "X = 'a:b'; Y = 'ok'\n";
    assert_eq!(
        module_symbols(visible)
            .into_iter()
            .map(|entry| entry.name)
            .collect::<Vec<_>>(),
        vec!["X".to_owned(), "Y".to_owned()]
    );
    assert_eq!(
        extract_text_from_source(visible, "t.py", "X").unwrap(),
        "a:b"
    );
    assert_eq!(
        extract_text_from_source(visible, "t.py", "Y").unwrap(),
        "ok"
    );
    for source in ["X = 1; Y = 2\n", "X = lambda: 1; Y = 2\n"] {
        assert_eq!(
            module_symbols(source)
                .into_iter()
                .map(|entry| entry.name)
                .collect::<Vec<_>>(),
            vec!["X".to_owned(), "Y".to_owned()]
        );
    }

    assert_eq!(
        module_symbols("match = lambda: 1; Y = 2\n")
            .into_iter()
            .map(|entry| entry.name)
            .collect::<Vec<_>>(),
        vec!["match".to_owned(), "Y".to_owned()]
    );
    for line in [
        "if cond: pass; Z = 1",
        "class C: pass; Z = 1",
        "for item in items: pass; Z = 1",
        "while cond: pass; Z = 1",
        "with ctx(): pass; Z = 1",
        "try: pass; Z = 1",
        "except ValueError: pass; Z = 1",
        "finally: pass; Z = 1",
        "else: pass; Z = 1",
        "elif cond: pass; Z = 1",
        "match value: pass; Z = 1",
        "match probe(x=1): pass; Z = 1",
        "case _: pass; Z = 1",
        "case Point(x=1): pass; Z = 1",
        "async def f(): pass; Z = 1",
        "async for item in items: pass; Z = 1",
        "async with ctx(): pass; Z = 1",
    ] {
        let source = format!("{line}\n");
        assert!(
            module_symbols(&source).is_empty(),
            "unexpected module symbol in {line}"
        );
        assert!(
            extract_text_from_source(&source, "t.py", "Z").is_err(),
            "inline suite symbol exposed in {line}"
        );
    }
}

#[test]
fn consumer_sites_match_ast_name_and_role_semantics() {
    assert!(sites("from p import t; def t(): pass\n", "p", "t").is_empty());
    assert!(sites("from p import t\nclass t():\n    pass\n", "p", "t").is_empty());
    assert!(sites("from p import t\nasync def t():\n    pass\n", "p", "t").is_empty());
    assert!(sites("from p import t\nobj.t(1)\n", "p", "t").is_empty());
    assert!(sites("from p import t\nimport t\n", "p", "t").is_empty());

    let parenthesized = sites("from p import t\n(t)(1)\n((t))(2)\n", "p", "t");
    assert_eq!(parenthesized.len(), 2);
    assert!(
        parenthesized
            .iter()
            .all(|site| site.role == CallRole::Other)
    );
    assert_eq!(
        parenthesized
            .iter()
            .map(|site| site.line)
            .collect::<Vec<_>>(),
        vec![2, 3]
    );

    let comparisons = concat!(
        "from p import t\n",
        "a = (t()) == 1\n",
        "b = x is not t()\n",
        "c = t() not in ys\n",
        "d = (t)(1) == 2\n",
    );
    let found = sites(comparisons, "p", "t");
    assert_eq!(found.len(), 4);
    assert!(
        found.iter().all(|site| site.role == CallRole::Comparison),
        "unexpected roles: {found:?}"
    );
    assert_eq!(
        found.iter().map(|site| site.line).collect::<Vec<_>>(),
        vec![2, 3, 4, 5]
    );
}

#[test]
fn named_unicode_escapes_decode_only_in_text_literals() {
    let source = concat!(
        "UPPER = '\\N{LATIN SMALL LETTER A}'\n",
        "LOWER = '\\N{latin small letter a}'\n",
        "FSTR = f'\\N{LATIN SMALL LETTER A}'\n",
        "BYTES = b'\\N{LATIN SMALL LETTER A}'\n",
        "RAW = r'\\N{LATIN SMALL LETTER A}'\n",
        "UNKNOWN = '\\N{NOT A REAL NAME}'\n",
        "OPEN = '\\N{LATIN SMALL LETTER A'\n",
        "AFTER = '}'\n",
    );
    let tokens = scan(source);
    let literals = string_literals(&tokens);
    assert_eq!(literals.len(), 8);
    assert_eq!(literals[0].value, "a");
    assert_eq!(literals[1].value, "a");
    assert_eq!(literals[2].value, "a");
    assert_eq!(literals[3].value, r"\N{LATIN SMALL LETTER A}");
    assert!(literals[3].bytes);
    assert_eq!(literals[4].value, r"\N{LATIN SMALL LETTER A}");
    assert!(literals[4].raw);
    assert_eq!(literals[5].value, r"\N{NOT A REAL NAME}");
    assert_eq!(literals[6].value, r"\N{LATIN SMALL LETTER A");
    assert_eq!(literals[7].value, "}");
}

#[test]
fn parenthesized_whitespace_patterns_are_recognized() {
    let seed = "a | b";
    let expected = neighbors("", "rx = re.compile(r'\\s+')", seed, 100).unwrap();
    assert!(!expected.is_empty());
    for change in [
        "rx = re.compile((r'\\s+'))",
        "rx = re.compile(((r\"\\s+\")))",
        "rx = re.compile(r'\\s' r'+')",
        "rx = re.compile((r'\\s' r'+'))",
        "rx = re.compile(('a' ' b'))",
    ] {
        let rows = neighbors("", change, seed, 100).unwrap();
        assert_eq!(rows, expected, "pattern not recognized in {change}");
    }
}

#[test]
fn python_separator_whitespace_is_handled_in_signals_and_variants() {
    for separator in ['\u{001c}', '\u{001d}', '\u{001e}', '\u{001f}'] {
        let change = format!("s == '{separator}'");
        let seed = format!("a{separator}b");
        let rows = neighbors("", &change, &seed, 1).unwrap();
        assert_eq!(
            rows,
            vec!["a b".to_owned()],
            "separator {separator:?} was not treated as whitespace"
        );
    }
}
