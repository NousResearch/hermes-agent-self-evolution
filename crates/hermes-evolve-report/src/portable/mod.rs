//! Portable summary reports rendered as HTML, Markdown, or JSON.

mod phase1;

use std::fmt::Write as _;
use std::path::Path;

use serde_json::Value;

use crate::error::{ReportError, Result};
use crate::fsutil::{atomic_write, is_symlink};
use crate::limits::{
    MAX_REPORT_BLOCKS, MAX_REPORT_BYTES, MAX_REPORT_CELLS, MAX_REPORT_ROWS, MAX_REPORT_SECTIONS,
    PORTABLE_SUMMARY_SCHEMA,
};
use crate::pyjson;

pub use phase1::{phase1_validation_summary, phase1_validation_summary_now};

/// Supported portable report formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportFormat {
    /// Hypertext Markup Language document with escaped content.
    Html,
    /// Markdown document with escaped inline text.
    Markdown,
    /// Indented JSON document.
    Json,
}

impl ReportFormat {
    /// Parse a format name, accepting common aliases case-insensitively.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "html" => Ok(Self::Html),
            "md" | "markdown" => Ok(Self::Markdown),
            "json" => Ok(Self::Json),
            _ => Err(ReportError::value(format!(
                "unsupported report format: {name}"
            ))),
        }
    }

    /// Return the canonical lower-case format name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Html => "html",
            Self::Markdown => "markdown",
            Self::Json => "json",
        }
    }

    /// Return the preferred file extension without a leading dot.
    pub fn extension(&self) -> &'static str {
        match self {
            Self::Html => "html",
            Self::Markdown => "md",
            Self::Json => "json",
        }
    }
}

/// A scalar value stored in a report table cell.
#[derive(Clone, Debug, PartialEq)]
pub enum ReportValue {
    /// Arbitrary text.
    Text(String),
    /// Signed integer value.
    Integer(i64),
    /// Finite floating-point value.
    Float(f64),
    /// Boolean value.
    Boolean(bool),
}

impl ReportValue {
    /// Construct a finite floating-point cell value.
    pub fn finite_float(value: f64) -> Result<Self> {
        if value.is_finite() {
            Ok(Self::Float(value))
        } else {
            Err(ReportError::value("non-finite float"))
        }
    }

    /// Validate that the value can be rendered and serialized.
    pub fn validate(&self) -> Result<()> {
        if let Self::Float(value) = self
            && !value.is_finite()
        {
            return Err(ReportError::value("non-finite float"));
        }
        Ok(())
    }

    /// Render the value as display text.
    pub fn render_text(&self) -> Result<String> {
        match self {
            Self::Text(text) => Ok(text.clone()),
            Self::Integer(value) => Ok(value.to_string()),
            Self::Float(value) => pyjson::format_float(*value),
            Self::Boolean(value) => Ok(if *value {
                "true".to_owned()
            } else {
                "false".to_owned()
            }),
        }
    }

    /// Convert the value into a JSON scalar after validation.
    fn json_value(&self) -> Result<Value> {
        match self {
            Self::Text(text) => Ok(Value::String(text.clone())),
            Self::Integer(value) => Ok(Value::from(*value)),
            Self::Float(value) => {
                let parsed = serde_json::Number::from_f64(*value)
                    .ok_or_else(|| ReportError::value("non-finite float"))?;
                Ok(Value::Number(parsed))
            }
            Self::Boolean(value) => Ok(Value::Bool(*value)),
        }
    }
}

/// A labeled metadata entry shown above the report body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReportField {
    /// Field label.
    pub label: String,
    /// Field value.
    pub value: String,
}

/// A headed group of report blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct SummarySection {
    /// Section heading.
    pub heading: String,
    /// Ordered blocks in the section.
    pub blocks: Vec<SummaryBlock>,
}

/// A typed content block inside a summary section.
#[derive(Clone, Debug, PartialEq)]
pub enum SummaryBlock {
    /// A paragraph of text.
    Paragraph {
        /// Paragraph body.
        text: String,
    },
    /// A subsection heading.
    Subheading {
        /// Subsection heading text.
        text: String,
    },
    /// An unordered list of items.
    Bullets {
        /// List item texts.
        items: Vec<String>,
    },
    /// An ordered list whose numbering is generated on render.
    Numbered {
        /// List item texts without numeric prefixes.
        items: Vec<String>,
    },
    /// A table with headers and typed cells.
    Table(ReportTable),
    /// A preformatted code block.
    Code {
        /// Literal code text.
        text: String,
    },
}

/// A table with a header row and typed cells.
#[derive(Clone, Debug, PartialEq)]
pub struct ReportTable {
    /// Column headings.
    pub columns: Vec<String>,
    /// Rows whose widths must match the column count.
    pub rows: Vec<Vec<ReportValue>>,
}

/// A structured summary document that can be rendered in portable formats.
#[derive(Clone, Debug, PartialEq)]
pub struct SummaryReport {
    /// Schema identifier written to JSON output.
    pub schema: String,
    /// Report title.
    pub title: String,
    /// Optional subtitle.
    pub subtitle: Option<String>,
    /// Key/value metadata entries.
    pub metadata: Vec<ReportField>,
    /// Ordered report sections.
    pub sections: Vec<SummarySection>,
    /// Footer lines.
    pub footer: Vec<String>,
}

/// Running structural totals checked before rendering.
#[derive(Default)]
struct ReportBudget {
    text_bytes: usize,
    blocks: usize,
    rows: usize,
    cells: usize,
}

impl ReportBudget {
    /// Account for one text value.
    fn add_text(&mut self, text: &str) -> Result<()> {
        let updated = self
            .text_bytes
            .checked_add(text.len())
            .ok_or_else(|| ReportError::value("report text size overflow"))?;
        if updated > MAX_REPORT_BYTES {
            return Err(ReportError::value("report text exceeds size limit"));
        }
        self.text_bytes = updated;
        Ok(())
    }

    /// Account for one content block.
    fn add_block(&mut self) -> Result<()> {
        self.blocks = self
            .blocks
            .checked_add(1)
            .ok_or_else(|| ReportError::value("report block count overflow"))?;
        if self.blocks > MAX_REPORT_BLOCKS {
            return Err(ReportError::value("too many report blocks"));
        }
        Ok(())
    }

    /// Account for table rows.
    fn add_rows(&mut self, additional: usize) -> Result<()> {
        self.rows = self
            .rows
            .checked_add(additional)
            .ok_or_else(|| ReportError::value("report row count overflow"))?;
        if self.rows > MAX_REPORT_ROWS {
            return Err(ReportError::value("too many report rows"));
        }
        Ok(())
    }

    /// Account for table cells.
    fn add_cells(&mut self, additional: usize) -> Result<()> {
        self.cells = self
            .cells
            .checked_add(additional)
            .ok_or_else(|| ReportError::value("report cell count overflow"))?;
        if self.cells > MAX_REPORT_CELLS {
            return Err(ReportError::value("too many report cells"));
        }
        Ok(())
    }
}

impl SummaryReport {
    /// Construct an empty report with the portable summary schema.
    pub fn empty() -> Self {
        Self {
            schema: PORTABLE_SUMMARY_SCHEMA.to_owned(),
            title: String::new(),
            subtitle: None,
            metadata: Vec::new(),
            sections: Vec::new(),
            footer: Vec::new(),
        }
    }

    /// Validate structural bounds and all scalar values.
    pub fn validate(&self) -> Result<()> {
        if self.sections.len() > MAX_REPORT_SECTIONS {
            return Err(ReportError::value("too many report sections"));
        }
        let mut budget = ReportBudget::default();
        budget.add_text(&self.schema)?;
        budget.add_text(&self.title)?;
        if let Some(subtitle) = &self.subtitle {
            budget.add_text(subtitle)?;
        }
        for field in &self.metadata {
            budget.add_text(&field.label)?;
            budget.add_text(&field.value)?;
        }
        for line in &self.footer {
            budget.add_text(line)?;
        }
        for section in &self.sections {
            budget.add_text(&section.heading)?;
            for block in &section.blocks {
                budget.add_block()?;
                validate_block(block, &mut budget)?;
            }
        }
        Ok(())
    }

    /// Render the report in the requested format.
    pub fn render(&self, format: ReportFormat) -> Result<String> {
        self.validate()?;
        let rendered = match format {
            ReportFormat::Html => render_html(self)?,
            ReportFormat::Markdown => render_markdown(self)?,
            ReportFormat::Json => render_json(self)?,
        };
        if rendered.len() > MAX_REPORT_BYTES {
            return Err(ReportError::value("rendered report exceeds size limit"));
        }
        Ok(rendered)
    }
}

/// Escape text for HTML element content and double-quoted attributes.
pub fn html_escape(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    for character in input.chars() {
        match character {
            '&' => output.push_str("&amp;"),
            '<' => output.push_str("&lt;"),
            '>' => output.push_str("&gt;"),
            '"' => output.push_str("&quot;"),
            '\'' => output.push_str("&#x27;"),
            other => output.push(other),
        }
    }
    output
}

/// Escape inline Markdown punctuation and raw HTML characters.
pub fn markdown_escape(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    for character in input.chars() {
        match character {
            '\\' => output.push_str("\\\\"),
            '`' => output.push_str("\\`"),
            '*' => output.push_str("\\*"),
            '_' => output.push_str("\\_"),
            '[' => output.push_str("\\["),
            ']' => output.push_str("\\]"),
            '<' => output.push_str("&lt;"),
            '>' => output.push_str("&gt;"),
            '&' => output.push_str("&amp;"),
            '|' => output.push_str("\\|"),
            '#' => output.push_str("\\#"),
            '~' => output.push_str("\\~"),
            other => output.push(other),
        }
    }
    output
}

/// Render a summary report in the requested format.
pub fn render_summary(report: &SummaryReport, format: ReportFormat) -> Result<String> {
    report.render(format)
}

/// Write a report atomically and refuse a symbolic-link target.
pub fn write_portable_report(
    path: &Path,
    report: &SummaryReport,
    format: ReportFormat,
) -> Result<()> {
    if is_symlink(path) {
        return Err(ReportError::value(
            "refusing to write through a symlinked report path",
        ));
    }
    let rendered = report.render(format)?;
    atomic_write(path, rendered.as_bytes())
}

/// Validate one non-table block.
fn validate_block(block: &SummaryBlock, budget: &mut ReportBudget) -> Result<()> {
    match block {
        SummaryBlock::Paragraph { text }
        | SummaryBlock::Subheading { text }
        | SummaryBlock::Code { text } => budget.add_text(text),
        SummaryBlock::Bullets { items } | SummaryBlock::Numbered { items } => {
            for entry in items {
                budget.add_text(entry)?;
            }
            Ok(())
        }
        SummaryBlock::Table(table) => validate_table(table, budget),
    }
}

/// Validate one table and its cells.
fn validate_table(table: &ReportTable, budget: &mut ReportBudget) -> Result<()> {
    if table.columns.len() > MAX_REPORT_CELLS {
        return Err(ReportError::value("too many table columns"));
    }
    for column in &table.columns {
        budget.add_text(column)?;
    }
    budget.add_rows(table.rows.len())?;
    if !table.rows.is_empty() {
        let table_cells = table
            .columns
            .len()
            .checked_mul(table.rows.len())
            .ok_or_else(|| ReportError::value("table cell count overflow"))?;
        budget.add_cells(table_cells)?;
    }
    for row in &table.rows {
        if row.len() != table.columns.len() {
            return Err(ReportError::value(
                "table row width does not match column count",
            ));
        }
        for cell in row {
            cell.validate()?;
            if let ReportValue::Text(text) = cell {
                budget.add_text(text)?;
            }
        }
    }
    Ok(())
}

/// Render a report as an HTML document.
fn render_html(report: &SummaryReport) -> Result<String> {
    let mut output = String::new();
    push_html_head(&mut output, &report.title);
    output.push_str("<header>\n<h1>");
    output.push_str(&html_escape(&report.title));
    output.push_str("</h1>\n");
    if let Some(subtitle) = &report.subtitle {
        output.push_str("<p class=\"subtitle\">");
        output.push_str(&html_escape(subtitle));
        output.push_str("</p>\n");
    }
    if !report.metadata.is_empty() {
        output.push_str("<dl class=\"meta\">\n");
        for field in &report.metadata {
            output.push_str("<dt>");
            output.push_str(&html_escape(&field.label));
            output.push_str("</dt><dd>");
            output.push_str(&html_escape(&field.value));
            output.push_str("</dd>\n");
        }
        output.push_str("</dl>\n");
    }
    output.push_str("</header>\n<main>\n");
    for section in &report.sections {
        output.push_str("<section>\n<h2>");
        output.push_str(&html_escape(&section.heading));
        output.push_str("</h2>\n");
        for block in &section.blocks {
            render_html_block(block, &mut output)?;
        }
        output.push_str("</section>\n");
    }
    output.push_str("</main>\n");
    if !report.footer.is_empty() {
        output.push_str("<footer>\n");
        for line in &report.footer {
            output.push_str("<p>");
            output.push_str(&html_escape(line));
            output.push_str("</p>\n");
        }
        output.push_str("</footer>\n");
    }
    output.push_str("</body>\n</html>\n");
    Ok(output)
}

/// Append the document head and inline style sheet.
fn push_html_head(output: &mut String, title: &str) {
    output.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    output.push_str(
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>",
    );
    output.push_str(&html_escape(title));
    output.push_str("</title>\n<style>\n");
    output.push_str("body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 60rem; padding: 0 1rem; color: #1a1a2e; line-height: 1.5; }\n");
    output.push_str("h1 { font-size: 2rem; margin-bottom: 0.25rem; }\n");
    output.push_str(".subtitle { color: #555555; font-size: 1.125rem; margin-top: 0; }\n");
    output.push_str(".meta { color: #555555; }\n");
    output.push_str("table { border-collapse: collapse; width: 100%; margin: 1rem 0; }\n");
    output.push_str(
        "th, td { border: 1px solid #cccccc; padding: 0.4rem 0.6rem; text-align: left; vertical-align: top; }\n",
    );
    output.push_str("th { background: #1a1a2e; color: #ffffff; }\n");
    output.push_str(
        "pre { background: #f5f5f5; border: 1px solid #dddddd; padding: 0.75rem; overflow-x: auto; }\n",
    );
    output.push_str("</style>\n</head>\n<body>\n");
}

/// Render one block into HTML.
fn render_html_block(block: &SummaryBlock, output: &mut String) -> Result<()> {
    match block {
        SummaryBlock::Paragraph { text } => {
            output.push_str("<p>");
            output.push_str(&html_escape(text));
            output.push_str("</p>\n");
        }
        SummaryBlock::Subheading { text } => {
            output.push_str("<h3>");
            output.push_str(&html_escape(text));
            output.push_str("</h3>\n");
        }
        SummaryBlock::Bullets { items } => {
            output.push_str("<ul>\n");
            for list_item in items {
                output.push_str("<li>");
                output.push_str(&html_escape(list_item));
                output.push_str("</li>\n");
            }
            output.push_str("</ul>\n");
        }
        SummaryBlock::Numbered { items } => {
            output.push_str("<ol>\n");
            for list_item in items {
                output.push_str("<li>");
                output.push_str(&html_escape(list_item));
                output.push_str("</li>\n");
            }
            output.push_str("</ol>\n");
        }
        SummaryBlock::Code { text } => {
            output.push_str("<pre><code>");
            output.push_str(&html_escape(text));
            output.push_str("</code></pre>\n");
        }
        SummaryBlock::Table(table) => render_html_table(table, output)?,
    }
    Ok(())
}

/// Render a table into HTML.
fn render_html_table(table: &ReportTable, output: &mut String) -> Result<()> {
    if table.columns.is_empty() {
        return Ok(());
    }
    output.push_str("<table>\n<thead><tr>");
    for column in &table.columns {
        output.push_str("<th>");
        output.push_str(&html_escape(column));
        output.push_str("</th>");
    }
    output.push_str("</tr></thead>\n<tbody>\n");
    for row in &table.rows {
        output.push_str("<tr>");
        for cell in row {
            output.push_str("<td>");
            let rendered = cell.render_text()?;
            output.push_str(&html_escape(&rendered));
            output.push_str("</td>");
        }
        output.push_str("</tr>\n");
    }
    output.push_str("</tbody>\n</table>\n");
    Ok(())
}

/// Normalize line endings to LF.
fn normalize_newlines(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Escape text that must fit on one Markdown line.
fn markdown_line(text: &str) -> String {
    let normalized = normalize_newlines(text);
    markdown_escape(&normalized.replace('\n', " "))
}

/// Escape a paragraph while keeping explicit line breaks.
fn markdown_paragraph(text: &str) -> String {
    let normalized = normalize_newlines(text);
    normalized
        .split('\n')
        .map(markdown_escape)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Find the longest run of backticks in code text.
fn longest_backtick_run(text: &str) -> usize {
    let mut longest = 0_usize;
    let mut current = 0_usize;
    for character in text.chars() {
        if character == '`' {
            current = current.saturating_add(1);
            longest = longest.max(current);
        } else {
            current = 0;
        }
    }
    longest
}

/// Wrap code text in a fence longer than any backtick run inside it.
fn markdown_code_block(text: &str) -> String {
    let normalized = normalize_newlines(text);
    let fence = "`".repeat(longest_backtick_run(&normalized).saturating_add(1).max(3));
    let mut output = String::new();
    output.push_str(&fence);
    output.push('\n');
    output.push_str(&normalized);
    if !normalized.ends_with('\n') {
        output.push('\n');
    }
    output.push_str(&fence);
    output
}

/// Render a report as Markdown.
fn render_markdown(report: &SummaryReport) -> Result<String> {
    let mut parts: Vec<String> = Vec::new();
    parts.push(format!("# {}", markdown_line(&report.title)));
    if let Some(subtitle) = &report.subtitle {
        parts.push(markdown_line(subtitle));
    }
    if !report.metadata.is_empty() {
        let mut metadata_block = String::new();
        for field in &report.metadata {
            let _ = writeln!(
                metadata_block,
                "- **{}:** {}",
                markdown_line(&field.label),
                markdown_line(&field.value)
            );
        }
        parts.push(metadata_block.trim_end().to_owned());
    }
    for section in &report.sections {
        parts.push(format!("## {}", markdown_line(&section.heading)));
        for block in &section.blocks {
            parts.push(render_markdown_block(block)?);
        }
    }
    if !report.footer.is_empty() {
        let mut footer_block = String::new();
        for (index, line) in report.footer.iter().enumerate() {
            if index > 0 {
                footer_block.push_str("  \n");
            }
            footer_block.push_str(&markdown_line(line));
        }
        parts.push(footer_block);
    }
    Ok(format!("{}\n", parts.join("\n\n")))
}

/// Render one block as Markdown.
fn render_markdown_block(block: &SummaryBlock) -> Result<String> {
    match block {
        SummaryBlock::Paragraph { text } => Ok(markdown_paragraph(text)),
        SummaryBlock::Subheading { text } => Ok(format!("### {}", markdown_line(text))),
        SummaryBlock::Bullets { items } => markdown_list(items, false),
        SummaryBlock::Numbered { items } => markdown_list(items, true),
        SummaryBlock::Table(table) => render_markdown_table(table),
        SummaryBlock::Code { text } => Ok(markdown_code_block(text)),
    }
}

/// Render a bulleted or numbered list.
fn markdown_list(entries: &[String], numbered: bool) -> Result<String> {
    let mut output = String::new();
    for (index, entry) in entries.iter().enumerate() {
        let line = markdown_line(entry);
        if numbered {
            let ordinal = index
                .checked_add(1)
                .ok_or_else(|| ReportError::value("numbered item overflow"))?;
            let _ = writeln!(output, "{ordinal}. {line}");
        } else {
            let _ = writeln!(output, "- {line}");
        }
    }
    Ok(output.trim_end().to_owned())
}

/// Render a table as a header row, divider, and body rows.
fn render_markdown_table(table: &ReportTable) -> Result<String> {
    if table.columns.is_empty() {
        return Ok(String::new());
    }
    let mut lines: Vec<String> = Vec::new();
    let headers: Vec<String> = table
        .columns
        .iter()
        .map(String::as_str)
        .map(markdown_line)
        .collect();
    lines.push(format!("| {} |", headers.join(" | ")));
    lines.push(format!("|{}", " --- |".repeat(table.columns.len())));
    for row in &table.rows {
        let mut cell_texts: Vec<String> = Vec::with_capacity(row.len());
        for cell in row {
            let rendered = cell.render_text()?;
            cell_texts.push(markdown_line(&rendered));
        }
        lines.push(format!("| {} |", cell_texts.join(" | ")));
    }
    Ok(lines.join("\n"))
}

/// Render a report as JSON with sorted keys.
fn render_json(report: &SummaryReport) -> Result<String> {
    let value = summary_json(report)?;
    let mut output = pyjson::to_pretty_string(&value)?;
    output.push('\n');
    Ok(output)
}

/// Convert a report into a JSON value.
fn summary_json(report: &SummaryReport) -> Result<Value> {
    let metadata: Vec<Value> = report.metadata.iter().map(field_json).collect();
    let mut section_values: Vec<Value> = Vec::with_capacity(report.sections.len());
    for section in &report.sections {
        let mut block_values: Vec<Value> = Vec::with_capacity(section.blocks.len());
        for block in &section.blocks {
            block_values.push(block_json(block)?);
        }
        let mut object = serde_json::Map::new();
        object.insert("heading".to_owned(), Value::String(section.heading.clone()));
        object.insert("blocks".to_owned(), Value::Array(block_values));
        section_values.push(Value::Object(object));
    }
    let footer: Vec<Value> = report.footer.iter().cloned().map(Value::String).collect();
    let mut root = serde_json::Map::new();
    root.insert("schema".to_owned(), Value::String(report.schema.clone()));
    root.insert("title".to_owned(), Value::String(report.title.clone()));
    root.insert(
        "subtitle".to_owned(),
        report
            .subtitle
            .as_ref()
            .map_or(Value::Null, |text| Value::String(text.clone())),
    );
    root.insert("metadata".to_owned(), Value::Array(metadata));
    root.insert("sections".to_owned(), Value::Array(section_values));
    root.insert("footer".to_owned(), Value::Array(footer));
    Ok(Value::Object(root))
}

/// Convert one metadata field into a JSON object.
fn field_json(field: &ReportField) -> Value {
    let mut object = serde_json::Map::new();
    object.insert("label".to_owned(), Value::String(field.label.clone()));
    object.insert("value".to_owned(), Value::String(field.value.clone()));
    Value::Object(object)
}

/// Convert one content block into a JSON object.
fn block_json(block: &SummaryBlock) -> Result<Value> {
    let mut object = serde_json::Map::new();
    match block {
        SummaryBlock::Paragraph { text } => insert_kind_text(&mut object, "paragraph", text),
        SummaryBlock::Subheading { text } => insert_kind_text(&mut object, "subheading", text),
        SummaryBlock::Code { text } => insert_kind_text(&mut object, "code", text),
        SummaryBlock::Bullets { items } => insert_kind_items(&mut object, "bullets", items),
        SummaryBlock::Numbered { items } => insert_kind_items(&mut object, "numbered", items),
        SummaryBlock::Table(table) => {
            object.insert("kind".to_owned(), Value::String("table".to_owned()));
            object.insert(
                "columns".to_owned(),
                Value::Array(table.columns.iter().cloned().map(Value::String).collect()),
            );
            let mut row_values: Vec<Value> = Vec::with_capacity(table.rows.len());
            for row in &table.rows {
                let mut cell_values: Vec<Value> = Vec::with_capacity(row.len());
                for cell in row {
                    cell_values.push(cell.json_value()?);
                }
                row_values.push(Value::Array(cell_values));
            }
            object.insert("rows".to_owned(), Value::Array(row_values));
        }
    }
    Ok(Value::Object(object))
}

/// Insert a text-kind block into a JSON object.
fn insert_kind_text(object: &mut serde_json::Map<String, Value>, kind: &str, text: &str) {
    object.insert("kind".to_owned(), Value::String(kind.to_owned()));
    object.insert("text".to_owned(), Value::String(text.to_owned()));
}

/// Insert an item-list block into a JSON object.
fn insert_kind_items(object: &mut serde_json::Map<String, Value>, kind: &str, items: &[String]) {
    object.insert("kind".to_owned(), Value::String(kind.to_owned()));
    object.insert(
        "items".to_owned(),
        Value::Array(items.iter().cloned().map(Value::String).collect()),
    );
}
