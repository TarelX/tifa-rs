//! TextGrid output: interval assembly, skip handling and Praat long-format
//! serialization, matching the python `textgrid` package byte-for-byte in
//! the cases produced by TIFA's `SaveTextGridCallback`.

/// How to handle zero-width (skipped) spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipHandling {
    /// Drop the whole sample when any span is zero-width.
    Discard,
    /// Exclude zero-width intervals (default).
    Omit,
    /// Assign 1ms intervals inside permitted gaps.
    Preserve,
}

/// Round to 3 decimals with Python's round-half-even semantics, then format
/// the way Python's `str(float)` would (minimal digits, `.0` for integers).
pub fn py_round3(value: f64) -> f64 {
    // Emulate CPython float rounding: correct decimal rounding of the exact
    // binary value, ties-to-even. Rust's fixed-precision formatting uses the
    // same exact-digit algorithm, so round-trip through it.
    let formatted = format!("{value:.3}");
    formatted.parse().unwrap_or(value)
}

/// Format like Python's `str(float)` for the finite, moderate-magnitude
/// values produced here.
pub fn py_float_str(value: f64) -> String {
    if value == value.trunc() && value.abs() < 1e15 {
        return format!("{value:.1}");
    }
    format!("{value}")
}

fn format_mark(text: &str) -> String {
    text.replace('"', "\"\"")
}

pub struct Interval {
    pub xmin: f64,
    pub xmax: f64,
    pub mark: String,
}

pub struct Tier {
    pub name: String,
    pub xmin: f64,
    pub xmax: f64,
    pub intervals: Vec<Interval>,
}

/// Fill temporal gaps with null-marked intervals, exactly like the python
/// package's `_fillInTheGaps`.
fn fill_in_the_gaps(tier: &Tier, null: &str) -> Vec<Interval> {
    let mut output = Vec::new();
    let mut prev_t = tier.xmin;
    for interval in &tier.intervals {
        if prev_t < interval.xmin {
            output.push(Interval {
                xmin: prev_t,
                xmax: interval.xmin,
                mark: null.to_string(),
            });
        }
        output.push(Interval {
            xmin: interval.xmin,
            xmax: interval.xmax,
            mark: if interval.mark.is_empty() && !null.is_empty() {
                null.to_string()
            } else {
                interval.mark.clone()
            },
        });
        prev_t = interval.xmax;
    }
    if prev_t < tier.xmax {
        output.push(Interval { xmin: prev_t, xmax: tier.xmax, mark: null.to_string() });
    }
    output
}

/// Serialize a complete TextGrid in Praat long format with LF newlines.
pub fn write_textgrid(tiers: &[Tier], xmax: f64, fill: &str) -> String {
    let mut out = String::new();
    out.push_str("File type = \"ooTextFile\"\n");
    out.push_str("Object class = \"TextGrid\"\n\n");
    out.push_str(&format!("xmin = {}\n", py_float_str(0.0)));
    out.push_str(&format!("xmax = {}\n", py_float_str(xmax)));
    out.push_str("tiers? <exists>\n");
    out.push_str(&format!("size = {}\n", tiers.len()));
    out.push_str("item []:\n");
    for (i, tier) in tiers.iter().enumerate() {
        out.push_str(&format!("\titem [{}]:\n", i + 1));
        out.push_str("\t\tclass = \"IntervalTier\"\n");
        out.push_str(&format!("\t\tname = \"{}\"\n", tier.name));
        out.push_str(&format!("\t\txmin = {}\n", py_float_str(tier.xmin)));
        out.push_str(&format!("\t\txmax = {}\n", py_float_str(xmax)));
        let output = fill_in_the_gaps(tier, fill);
        out.push_str(&format!("\t\tintervals: size = {}\n", output.len()));
        for (j, interval) in output.iter().enumerate() {
            out.push_str(&format!("\t\t\tintervals [{}]:\n", j + 1));
            out.push_str(&format!("\t\t\t\txmin = {}\n", py_float_str(interval.xmin)));
            out.push_str(&format!("\t\t\t\txmax = {}\n", py_float_str(interval.xmax)));
            out.push_str(&format!("\t\t\t\ttext = \"{}\"\n", format_mark(&interval.mark)));
        }
    }
    out
}

/// Place 1ms skipped intervals inside permitted gaps, then repair overlaps.
///
/// Exact port of `_preserve_skipped_spans`. Inputs must already be rounded
/// to milliseconds; works in integer milliseconds.
pub fn preserve_skipped_spans(
    spans: &[(f64, f64)],
    groups: &[i64],
    total_duration: f64,
) -> (Vec<(f64, f64)>, f64) {
    let original: Vec<(i64, i64)> = spans
        .iter()
        .map(|&(s, e)| ((s * 1000.0).round() as i64, (e * 1000.0).round() as i64))
        .collect();
    let mut duration_ms = (total_duration * 1000.0).round() as i64;
    let n = original.len();
    let mut intervals: Vec<(i64, i64)> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let left = intervals.last().map(|iv| iv.1).unwrap_or(0);
        let (onset, offset) = original[i];
        if offset > onset {
            let onset = onset.max(left);
            intervals.push((onset, (offset).max(onset + 1)));
            i += 1;
            continue;
        }
        let mut end = i + 1;
        while end < n && original[end].0 >= original[end].1 {
            end += 1;
        }
        let right = left.max(if end < n { original[end].0 } else { duration_ms });
        let mut gap_index = i;
        while gap_index <= end {
            // The first two guards short-circuit before indexing, so
            // `groups[gap_index]` is only evaluated for gap_index < n.
            if gap_index == 0 || gap_index == n || groups[gap_index - 1] != groups[gap_index] {
                break;
            }
            gap_index += 1;
        }
        let left_count = (gap_index.min(end)) - i;
        let right_count = end - i - left_count;
        for k in 0..left_count {
            intervals.push((left + k as i64, left + k as i64 + 1));
        }
        let right_start = (left + left_count as i64).max(right - right_count as i64);
        for k in 0..right_count {
            intervals.push((right_start + k as i64, right_start + k as i64 + 1));
        }
        i = end;
    }
    if let Some(last) = intervals.last() {
        duration_ms = duration_ms.max(last.1);
    }
    (
        intervals
            .iter()
            .map(|&(s, e)| (s as f64 / 1000.0, e as f64 / 1000.0))
            .collect(),
        duration_ms as f64 / 1000.0,
    )
}

/// Inputs for assembling one sample's TextGrid, mirroring the predict-loop
/// result dictionary of the Python pipeline.
pub struct SampleResult {
    /// Semantic word ID per phone (1-based).
    pub words: Vec<i64>,
    /// Pronunciation group ID per phone (1-based).
    pub groups: Vec<i64>,
    /// Spans in seconds, ordered per phone.
    pub spans: Vec<(f64, f64)>,
    /// Phone labels (language prefix already stripped by the caller).
    pub phonemes: Vec<String>,
    /// Semantic word texts, indexed by word ID - 1.
    pub texts: Vec<String>,
    /// Group scripts, indexed by group ID - 1.
    pub group_scripts: Vec<String>,
    /// Total audio duration in seconds before extension.
    pub total_duration: f64,
}

pub enum Assembly {
    /// Sample produced a TextGrid.
    Written { tiers: Vec<Tier>, xmax: f64 },
    /// Sample dropped by the skip policy.
    Dropped,
}

/// Assemble the 3-tier TextGrid structure for one sample.
///
/// Exact port of steps 1-6 in `SaveTextGridCallback.on_predict_batch_end`.
pub fn assemble_textgrid(result: &SampleResult, skip_handling: SkipHandling) -> Assembly {
    let eps = 0.001f64;
    let mut total_duration = py_round3(result.total_duration);
    // Step 1: round spans to 3 decimals.
    let mut spans: Vec<(f64, f64)> = result
        .spans
        .iter()
        .map(|&(s, e)| (py_round3(s), py_round3(e)))
        .collect();
    let mut phonemes = result.phonemes.clone();
    let mut groups = result.groups.clone();
    let mut words = result.words.clone();

    // Step 2: identify zero-width spans.
    let zero_idx: Vec<usize> = (0..spans.len()).filter(|&i| spans[i].0 >= spans[i].1).collect();

    // Step 3: skip handling.
    match skip_handling {
        SkipHandling::Discard => {
            if !zero_idx.is_empty() {
                return Assembly::Dropped;
            }
        }
        SkipHandling::Omit => {
            if !zero_idx.is_empty() {
                let keep: Vec<usize> =
                    (0..spans.len()).filter(|i| !zero_idx.contains(i)).collect();
                if keep.is_empty() {
                    return Assembly::Dropped;
                }
                spans = keep.iter().map(|&i| spans[i]).collect();
                phonemes = keep.iter().map(|&i| phonemes[i].clone()).collect();
                groups = keep.iter().map(|&i| groups[i]).collect();
                words = keep.iter().map(|&i| words[i]).collect();
            }
        }
        SkipHandling::Preserve => {
            let (fixed, dur) = preserve_skipped_spans(&spans, &groups, total_duration);
            spans = fixed;
            total_duration = dur;
        }
    }

    let n = spans.len();
    if n == 0 {
        return Assembly::Dropped;
    }

    // Step 4: prebuild phone intervals with monotonic repair.
    let mut phone_intervals: Vec<(f64, f64, String)> = Vec::with_capacity(n);
    for idx in 0..n {
        let (mut onset, mut offset) = spans[idx];
        if let Some(last) = phone_intervals.last() {
            if onset < last.1 {
                onset = last.1;
            }
        }
        if offset <= onset {
            offset = onset + eps;
        }
        phone_intervals.push((onset, offset, phonemes[idx].clone()));
    }
    if let Some(last) = phone_intervals.last() {
        if last.1 > total_duration {
            total_duration = last.1;
        }
    }

    // Step 5: aggregate semantic words and pronunciation groups.
    let mut tiers = Vec::new();
    for (name, owners, labels) in [
        ("texts", &words, &result.texts),
        ("words", &groups, &result.group_scripts),
    ] {
        let mut intervals: Vec<Interval> = Vec::new();
        let mut i = 0usize;
        while i < n {
            let owner = owners[i];
            let mut j = i + 1;
            while j < n && owners[j] == owner {
                j += 1;
            }
            let mut onset = phone_intervals[i].0;
            let mut offset = phone_intervals[j - 1].1;
            if let Some(last) = intervals.last() {
                if onset < last.xmax {
                    onset = last.xmax;
                }
            }
            if offset <= onset {
                offset = onset + eps;
            }
            intervals.push(Interval {
                xmin: onset,
                xmax: offset,
                mark: labels[(owner - 1) as usize].clone(),
            });
            i = j;
        }
        tiers.push(Tier { name: name.to_string(), xmin: 0.0, xmax: total_duration, intervals });
    }

    // Step 6: phones tier.
    let phone_tier = Tier {
        name: "phones".to_string(),
        xmin: 0.0,
        xmax: total_duration,
        intervals: phone_intervals
            .iter()
            .map(|(s, e, m)| Interval { xmin: *s, xmax: *e, mark: m.clone() })
            .collect(),
    };
    tiers.push(phone_tier);

    Assembly::Written { tiers, xmax: total_duration }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_float_formatting() {
        assert_eq!(py_float_str(0.0), "0.0");
        assert_eq!(py_float_str(2.0), "2.0");
        assert_eq!(py_float_str(0.3), "0.3");
        assert_eq!(py_float_str(1.25), "1.25");
    }

    #[test]
    fn round3_half_even() {
        // Verified against CPython: exact-binary rounding, ties to even.
        assert_eq!(py_round3(0.0005), 0.001);
        assert_eq!(py_round3(1.2345), 1.234);
        assert_eq!(py_round3(0.0015), 0.002);
        assert_eq!(py_round3(2.5), 2.5);
    }

    #[test]
    fn simple_assembly() {
        let result = SampleResult {
            words: vec![1, 1],
            groups: vec![1, 1],
            spans: vec![(0.0, 0.5), (0.5, 1.0)],
            phonemes: vec!["a".into(), "b".into()],
            texts: vec!["ab".into()],
            group_scripts: vec!["ab".into()],
            total_duration: 1.0,
        };
        let Assembly::Written { tiers, xmax } = assemble_textgrid(&result, SkipHandling::Omit) else {
            panic!("expected written assembly");
        };
        assert_eq!(tiers.len(), 3);
        assert_eq!(xmax, 1.0);
        assert_eq!(tiers[0].intervals.len(), 1);
        assert_eq!(tiers[2].intervals.len(), 2);
    }

    #[test]
    fn serialization_shape() {
        let tier = Tier {
            name: "phones".into(),
            xmin: 0.0,
            xmax: 1.0,
            intervals: vec![Interval { xmin: 0.2, xmax: 0.8, mark: "a".into() }],
        };
        let text = write_textgrid(&[tier], 1.0, "");
        // Gaps filled with empty-mark intervals on both sides.
        assert!(text.contains("intervals: size = 3"));
        assert!(text.contains("xmin = 0.2"));
        assert!(text.starts_with("File type = \"ooTextFile\"\nObject class = \"TextGrid\"\n\n"));
    }
}
