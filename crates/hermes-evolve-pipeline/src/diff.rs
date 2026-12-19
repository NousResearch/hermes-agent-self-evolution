//! Deterministic unified diff generation for run artifacts.

/// Maximum dynamic-programming cells allocated for a line-based LCS diff.
const MAX_LCS_CELLS: usize = 4_000_000;
/// Number of unchanged context lines emitted around each change group.
const CONTEXT_LINES: usize = 3;

/// Render a unified diff between two documents with portable hunk headers.
///
/// The output begins with `--- {fromfile}` and `+++ {tofile}` headers and uses
/// three lines of context. An identical pair returns an empty string. Documents
/// too large for the bounded LCS table fall back to one whole-document hunk.
pub fn unified_diff(baseline: &str, evolved: &str, fromfile: &str, tofile: &str) -> String {
    if baseline == evolved {
        return String::new();
    }
    let baseline_lines = split_lines_keep_ends(baseline);
    let evolved_lines = split_lines_keep_ends(evolved);
    let opcodes = lcs_opcodes(&baseline_lines, &evolved_lines);
    let groups = match opcodes {
        Some(ref opcodes) => build_groups(
            opcodes,
            baseline_lines.len(),
            evolved_lines.len(),
            CONTEXT_LINES,
        ),
        None => vec![Group {
            i1: 0,
            i2: baseline_lines.len(),
            j1: 0,
            j2: evolved_lines.len(),
        }],
    };
    if groups.is_empty() {
        return String::new();
    }
    let mut output = String::new();
    output.push_str("--- ");
    output.push_str(fromfile);
    output.push('\n');
    output.push_str("+++ ");
    output.push_str(tofile);
    output.push('\n');
    match opcodes {
        Some(opcodes) => {
            for group in &groups {
                render_group(
                    &mut output,
                    &opcodes,
                    &baseline_lines,
                    &evolved_lines,
                    group,
                );
            }
        }
        None => {
            render_coarse_group(&mut output, &baseline_lines, &evolved_lines, &groups[0]);
        }
    }
    output
}

/// Split text into lines that keep their terminating newline characters.
fn split_lines_keep_ends(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    text.split_inclusive('\n').collect()
}

/// Hunk grouping tags derived from a line alignment.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OpTag {
    Equal,
    Delete,
    Insert,
    Replace,
}

/// One contiguous alignment operation over baseline and evolved line ranges.
#[derive(Clone, Copy)]
struct Opcode {
    tag: OpTag,
    i1: usize,
    i2: usize,
    j1: usize,
    j2: usize,
}

/// A hunk range expanded by context lines.
#[derive(Clone, Copy)]
struct Group {
    i1: usize,
    i2: usize,
    j1: usize,
    j2: usize,
}

/// Compute line opcodes through a bounded longest-common-subsequence table.
fn lcs_opcodes(baseline: &[&str], evolved: &[&str]) -> Option<Vec<Opcode>> {
    let rows = baseline.len().checked_add(1)?;
    let columns = evolved.len().checked_add(1)?;
    let cells = rows.checked_mul(columns)?;
    if cells > MAX_LCS_CELLS {
        return None;
    }
    let mut table = vec![0_u32; cells];
    for i in (0..baseline.len()).rev() {
        for j in (0..evolved.len()).rev() {
            let value = if baseline[i] == evolved[j] {
                table[(i + 1) * columns + j + 1].saturating_add(1)
            } else {
                table[(i + 1) * columns + j].max(table[i * columns + j + 1])
            };
            table[i * columns + j] = value;
        }
    }
    let mut raw = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < baseline.len() || j < evolved.len() {
        if i < baseline.len() && j < evolved.len() && baseline[i] == evolved[j] {
            let start_i = i;
            let start_j = j;
            while i < baseline.len() && j < evolved.len() && baseline[i] == evolved[j] {
                i += 1;
                j += 1;
            }
            raw.push(Opcode {
                tag: OpTag::Equal,
                i1: start_i,
                i2: i,
                j1: start_j,
                j2: j,
            });
        } else if j >= evolved.len()
            || (i < baseline.len() && table[(i + 1) * columns + j] >= table[i * columns + j + 1])
        {
            raw.push(Opcode {
                tag: OpTag::Delete,
                i1: i,
                i2: i + 1,
                j1: j,
                j2: j,
            });
            i += 1;
        } else {
            raw.push(Opcode {
                tag: OpTag::Insert,
                i1: i,
                i2: i,
                j1: j,
                j2: j + 1,
            });
            j += 1;
        }
    }
    Some(coalesce(raw))
}

/// Merge adjacent delete and insert operations into replace ranges.
fn coalesce(raw: Vec<Opcode>) -> Vec<Opcode> {
    let mut output: Vec<Opcode> = Vec::new();
    for opcode in raw {
        if opcode.tag == OpTag::Equal {
            output.push(opcode);
            continue;
        }
        if let Some(last) = output.last_mut()
            && last.tag != OpTag::Equal
            && last.i2 == opcode.i1
            && last.j2 == opcode.j1
        {
            last.tag = OpTag::Replace;
            last.i2 = opcode.i2;
            last.j2 = opcode.j2;
            continue;
        }
        output.push(Opcode {
            tag: OpTag::Replace,
            ..opcode
        });
    }
    output
}

/// Group changed opcodes and expand each group by the context window.
fn build_groups(
    opcodes: &[Opcode],
    baseline_len: usize,
    evolved_len: usize,
    context: usize,
) -> Vec<Group> {
    let mut groups = Vec::new();
    let mut current: Option<(usize, usize, usize, usize)> = None;
    let mut gap = 0usize;
    let max_gap = context.saturating_mul(2);
    for opcode in opcodes {
        if opcode.tag == OpTag::Equal {
            if current.is_some() {
                gap = gap.saturating_add(opcode.i2.saturating_sub(opcode.i1));
            }
            continue;
        }
        if let Some((i1, i2, j1, j2)) = current {
            if gap > max_gap {
                groups.push(expand_group(
                    (i1, i2, j1, j2),
                    baseline_len,
                    evolved_len,
                    context,
                ));
                current = Some((opcode.i1, opcode.i2, opcode.j1, opcode.j2));
            } else {
                current = Some((
                    i1.min(opcode.i1),
                    i2.max(opcode.i2),
                    j1.min(opcode.j1),
                    j2.max(opcode.j2),
                ));
            }
        } else {
            current = Some((opcode.i1, opcode.i2, opcode.j1, opcode.j2));
        }
        gap = 0;
    }
    if let Some(span) = current {
        groups.push(expand_group(span, baseline_len, evolved_len, context));
    }
    groups
}

/// Expand one change span by context lines, clamped to document bounds.
fn expand_group(
    span: (usize, usize, usize, usize),
    baseline_len: usize,
    evolved_len: usize,
    context: usize,
) -> Group {
    let (i1, i2, j1, j2) = span;
    Group {
        i1: i1.saturating_sub(context),
        i2: i2.saturating_add(context).min(baseline_len),
        j1: j1.saturating_sub(context),
        j2: j2.saturating_add(context).min(evolved_len),
    }
}

/// Emit one hunk header and its prefixed lines.
fn render_group(
    output: &mut String,
    opcodes: &[Opcode],
    baseline: &[&str],
    evolved: &[&str],
    group: &Group,
) {
    output.push_str("@@ -");
    output.push_str(&format_range(group.i1, group.i2));
    output.push_str(" +");
    output.push_str(&format_range(group.j1, group.j2));
    output.push_str(" @@\n");
    for opcode in opcodes {
        match opcode.tag {
            OpTag::Equal => {
                let lo = opcode.i1.max(group.i1);
                let hi = opcode.i2.min(group.i2);
                push_range(output, ' ', baseline, lo, hi);
            }
            OpTag::Delete => {
                let lo = opcode.i1.max(group.i1);
                let hi = opcode.i2.min(group.i2);
                push_range(output, '-', baseline, lo, hi);
            }
            OpTag::Insert => {
                let lo = opcode.j1.max(group.j1);
                let hi = opcode.j2.min(group.j2);
                push_range(output, '+', evolved, lo, hi);
            }
            OpTag::Replace => {
                let i_lo = opcode.i1.max(group.i1);
                let i_hi = opcode.i2.min(group.i2);
                push_range(output, '-', baseline, i_lo, i_hi);
                let j_lo = opcode.j1.max(group.j1);
                let j_hi = opcode.j2.min(group.j2);
                push_range(output, '+', evolved, j_lo, j_hi);
            }
        }
    }
}

/// Emit a clipped line range with a diff prefix.
fn push_range(output: &mut String, prefix: char, lines: &[&str], lo: usize, hi: usize) {
    if let Some(slice) = lines.get(lo..hi) {
        for line in slice {
            push_line(output, prefix, line);
        }
    }
}

/// Emit a whole-document replacement hunk when LCS bounds are exceeded.
fn render_coarse_group(output: &mut String, baseline: &[&str], evolved: &[&str], group: &Group) {
    output.push_str("@@ -");
    output.push_str(&format_range(group.i1, group.i2));
    output.push_str(" +");
    output.push_str(&format_range(group.j1, group.j2));
    output.push_str(" @@\n");
    for line in baseline {
        push_line(output, '-', line);
    }
    for line in evolved {
        push_line(output, '+', line);
    }
}

/// Format one hunk range using the compact single-line form when possible.
fn format_range(start: usize, stop: usize) -> String {
    let length = stop.saturating_sub(start);
    let beginning = start.saturating_add(1);
    if length == 1 {
        return beginning.to_string();
    }
    let display_start = if length == 0 {
        beginning.saturating_sub(1)
    } else {
        beginning
    };
    format!("{display_start},{length}")
}

/// Append one prefixed diff line, ensuring the output ends with a newline.
fn push_line(output: &mut String, prefix: char, line: &str) {
    output.push(prefix);
    output.push_str(line);
    if !line.ends_with('\n') {
        output.push('\n');
    }
}
