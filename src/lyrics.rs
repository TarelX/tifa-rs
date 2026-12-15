//! Lyric timing exports: enhanced LRC (per-word inline timestamps) and
//! structured JSON, derived from the aligned `texts` tier.
//!
//! Line structure is reconstructed from the input transcript's newlines:
//! each input line is normalized with the same primitives the G2P pipeline
//! uses (split -> filter-punctuation -> strip-whitespace -> lowercase) and
//! matched against the aligned token stream in order. Tokens dropped during
//! alignment (OOV discard, zero-width omit) are simply absent from the
//! stream; matching is order-driven and tolerant of such gaps.

use serde::Serialize;

use crate::g2p::preprocess;
use crate::g2p::text::split_words;

/// One aligned lyric token (Chinese character or English word).
#[derive(Clone, Debug)]
pub struct TimedToken {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// Normalize one input line into the token sequence the pipeline would
/// produce for it. Returns original-cased tokens paired with their
/// lowercase comparison form.
fn line_tokens(line: &str) -> Vec<(String, String)> {
    let split: Vec<String> = split_words(line);
    let no_punct = preprocess::filter_punctuation(&split);
    let stripped = preprocess::strip_whitespace(&no_punct);
    let lowered = preprocess::lowercase(&stripped);
    stripped
        .into_iter()
        .zip(lowered)
        .map(|(orig, low)| (orig, low))
        .collect()
}

/// A transcript line with its matched timed tokens.
pub struct TimedLine {
    /// Verbatim input line text (trimmed).
    pub text: String,
    /// Matched tokens in order, with original-cased display text.
    pub tokens: Vec<TimedToken>,
    pub start: f64,
    pub end: f64,
}

/// Match transcript lines against the aligned token stream.
///
/// Greedy order-driven walk: stream tokens never contain anything the input
/// lacks, so a mismatch means the input token was dropped during alignment
/// (OOV/skip) — advance the expectation only. Tokens in the stream that no
/// line claims are returned as leftovers (should not normally happen).
pub fn match_lines(transcript: &str, stream: &[TimedToken]) -> (Vec<TimedLine>, Vec<TimedToken>) {
    let mut lines = Vec::new();
    let mut pos = 0usize; // stream cursor
    for raw_line in transcript.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let expected = line_tokens(trimmed);
        if expected.is_empty() {
            continue;
        }
        let mut matched: Vec<TimedToken> = Vec::new();
        for (orig, low) in &expected {
            if pos >= stream.len() {
                break;
            }
            if stream[pos].text.to_lowercase() == *low {
                matched.push(TimedToken {
                    text: orig.clone(),
                    start: stream[pos].start,
                    end: stream[pos].end,
                });
                pos += 1;
            }
            // else: token dropped during alignment — skip expectation only.
        }
        if matched.is_empty() {
            continue;
        }
        let start = matched.first().unwrap().start;
        let end = matched.last().unwrap().end;
        lines.push(TimedLine { text: trimmed.to_string(), tokens: matched, start, end });
    }
    let leftover: Vec<TimedToken> = stream[pos..].to_vec();
    (lines, leftover)
}

/// LRC timestamp `[mm:ss.xx]` (centiseconds, minutes unbounded).
fn lrc_ts(t: f64) -> String {
    let cs = (t * 100.0).round() as u64;
    let minutes = cs / 6000;
    let seconds = (cs % 6000) / 100;
    let centi = cs % 100;
    format!("[{minutes:02}:{seconds:02}.{centi:02}]")
}

fn inline_ts(t: f64) -> String {
    let cs = (t * 100.0).round() as u64;
    let minutes = cs / 6000;
    let seconds = (cs % 6000) / 100;
    let centi = cs % 100;
    format!("<{minutes:02}:{seconds:02}.{centi:02}>")
}

/// Enhanced LRC: line-start tag, then `<ts>word` inline tags per token.
/// Words are space-separated; Chinese characters need no separator.
pub fn write_lrc(lines: &[TimedLine]) -> String {
    let mut out = String::new();
    for line in lines {
        out.push_str(&lrc_ts(line.start));
        for tok in &line.tokens {
            out.push_str(&inline_ts(tok.start));
            out.push_str(&tok.text);
            // Separate consecutive latin words; CJK needs no spaces.
            if tok.text.chars().last().is_some_and(|c| c.is_ascii_alphanumeric()) {
                out.push(' ');
            }
        }
        out.push('\n');
    }
    out
}

#[derive(Serialize)]
struct JsonToken {
    text: String,
    start: f64,
    end: f64,
}

#[derive(Serialize)]
struct JsonLine {
    text: String,
    start: f64,
    end: f64,
    tokens: Vec<JsonToken>,
}

#[derive(Serialize)]
struct JsonLyrics {
    duration: f64,
    lines: Vec<JsonLine>,
    /// Flat aligned token stream, authoritative for programmatic use.
    tokens: Vec<JsonToken>,
}

pub fn write_json(lines: &[TimedLine], stream: &[TimedToken], duration: f64) -> String {
    let doc = JsonLyrics {
        duration,
        lines: lines
            .iter()
            .map(|l| JsonLine {
                text: l.text.clone(),
                start: l.start,
                end: l.end,
                tokens: l
                    .tokens
                    .iter()
                    .map(|t| JsonToken { text: t.text.clone(), start: t.start, end: t.end })
                    .collect(),
            })
            .collect(),
        tokens: stream
            .iter()
            .map(|t| JsonToken { text: t.text.clone(), start: t.start, end: t.end })
            .collect(),
    };
    serde_json::to_string_pretty(&doc).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(text: &str, start: f64, end: f64) -> TimedToken {
        TimedToken { text: text.into(), start, end }
    }

    #[test]
    fn multiline_matching() {
        let transcript = "你好世界\nhello world\n再见";
        let stream = vec![
            tok("你", 0.0, 0.5),
            tok("好", 0.5, 1.0),
            tok("世", 1.0, 1.5),
            tok("界", 1.5, 2.0),
            tok("hello", 2.5, 3.0),
            tok("world", 3.0, 3.5),
            tok("再", 4.0, 4.5),
            tok("见", 4.5, 5.0),
        ];
        let (lines, leftover) = match_lines(transcript, &stream);
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0].text, "你好世界");
        assert_eq!(lines[0].tokens.len(), 4);
        assert_eq!((lines[0].start, lines[0].end), (0.0, 2.0));
        assert_eq!(lines[1].tokens.len(), 2);
        assert_eq!((lines[1].start, lines[1].end), (2.5, 3.5));
        assert_eq!(lines[2].tokens.len(), 2);
        assert!(leftover.is_empty());
    }

    #[test]
    fn dropped_tokens_are_skipped() {
        // OOV/skip removal: 好 and world missing from the stream.
        let transcript = "你好世界\nhello world";
        let stream = vec![
            tok("你", 0.0, 0.5),
            tok("世", 1.0, 1.5),
            tok("界", 1.5, 2.0),
            tok("hello", 2.5, 3.0),
        ];
        let (lines, leftover) = match_lines(transcript, &stream);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].tokens.len(), 3); // 你世界
        assert_eq!(lines[0].tokens[0].text, "你");
        assert_eq!(lines[0].tokens[1].text, "世");
        assert_eq!(lines[1].tokens.len(), 1); // hello only
        assert!(leftover.is_empty());
    }

    #[test]
    fn repeated_tokens_across_lines() {
        let transcript = "想你\n想你";
        let stream = vec![
            tok("想", 0.0, 0.5),
            tok("你", 0.5, 1.0),
            tok("想", 2.0, 2.5),
            tok("你", 2.5, 3.0),
        ];
        let (lines, _) = match_lines(transcript, &stream);
        assert_eq!(lines.len(), 2);
        assert_eq!((lines[0].start, lines[0].end), (0.0, 1.0));
        assert_eq!((lines[1].start, lines[1].end), (2.0, 3.0));
    }

    #[test]
    fn punctuation_and_case() {
        let transcript = "Hello, World!\n不要，放弃";
        let stream = vec![
            tok("hello", 0.0, 0.5),
            tok("world", 0.5, 1.0),
            tok("不", 1.5, 2.0),
            tok("要", 2.0, 2.5),
            tok("放", 2.5, 3.0),
            tok("弃", 3.0, 3.5),
        ];
        let (lines, _) = match_lines(transcript, &stream);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].tokens.len(), 2);
        // Display text keeps original case.
        assert_eq!(lines[0].tokens[0].text, "Hello");
        assert_eq!(lines[1].tokens.len(), 4);
    }

    #[test]
    fn lrc_format() {
        let lines = vec![TimedLine {
            text: "你好".into(),
            tokens: vec![
                TimedToken { text: "你".into(), start: 0.5, end: 1.0 },
                TimedToken { text: "好".into(), start: 1.0, end: 1.5 },
            ],
            start: 0.5,
            end: 1.5,
        }];
        let lrc = write_lrc(&lines);
        assert_eq!(lrc, "[00:00.50]<00:00.50>你<00:01.00>好\n");
    }
}
