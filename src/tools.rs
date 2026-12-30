//! Tools the model can call. It only ever writes a request; the program decides
//! whether and how to carry it out. Files are read-only and limited to one folder.

use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};

/// Larger files are refused, rather than loaded to show a small part of them.
const MAX_FILE: u64 = 10 << 20;

/// The tool section of the system prompt, as the GGUF's chat template renders it.
pub const DEFINITIONS: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas
{"name": "read_file", "description": "Read a text file in the user's folder. Long files are returned in parts.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path relative to the user's folder"}, "start_line": {"type": "integer", "description": "First line to return, 1 by default"}}, "required": ["path"], "additionalProperties": false}}

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;

/// A request written by the model.
#[derive(Debug, PartialEq)]
pub struct Call {
    pub name: String,
    args: Vec<(String, String)>,
}

impl Call {
    pub fn parse(text: &str) -> Result<Self> {
        let (_, rest) = text
            .split_once("<atem:invoke name=\"")
            .context("no <atem:invoke> in the tool call")?;
        let (name, mut rest) = rest.split_once("\">").context("unfinished tool call")?;
        let mut args = Vec::new();
        while let Some((_, parameter)) = rest.split_once("<atem:parameter name=\"") {
            let (key, value) = parameter
                .split_once("\">")
                .context("unfinished parameter")?;
            let (value, after) = value
                .split_once("</atem:parameter>")
                .context("unfinished parameter")?;
            args.push((key.to_owned(), value.to_owned()));
            rest = after;
        }
        Ok(Self {
            name: name.to_owned(),
            args,
        })
    }

    fn arg(&self, key: &str) -> Option<&str> {
        let (_, value) = self.args.iter().find(|(k, _)| k == key)?;
        Some(value)
    }
}

/// For showing the user what is being done.
impl std::fmt::Display for Call {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", self.name.escape_debug())?;
        self.args
            .iter()
            .try_for_each(|(key, value)| write!(f, " {}={value:?}", key.escape_debug()))
    }
}

/// The folder the model may read from.
pub struct Files {
    root: PathBuf,
}

impl Files {
    pub fn new(root: &Path) -> Result<Self> {
        let root = root
            .canonicalize()
            .with_context(|| format!("open folder {}", root.display()))?;
        ensure!(root.is_dir(), "{} is not a folder", root.display());
        Ok(Self { root })
    }

    /// Carry out a call, returning about `max_bytes` of output at most.
    pub fn run(&self, call: &Call, max_bytes: usize) -> Result<String> {
        match call.name.as_str() {
            "read_file" => {
                let path = call.arg("path").context("missing parameter: path")?;
                let start = match call.arg("start_line") {
                    Some(line) => line
                        .trim()
                        .parse()
                        .context("start_line is not a line number")?,
                    None => 1,
                };
                self.read_file(path.trim(), start, max_bytes)
            }
            name => bail!("unknown tool: {name}"),
        }
    }

    fn read_file(&self, path: &str, start: usize, max_bytes: usize) -> Result<String> {
        // Resolves ".." and symlinks, so the check is on the file really opened.
        // The error is the same either way, to say nothing about other folders.
        let full = self
            .root
            .join(path)
            .canonicalize()
            .ok()
            .filter(|full| full.starts_with(&self.root))
            .with_context(|| format!("{path}: no such file in the user's folder"))?;
        let meta = full.metadata()?;
        ensure!(meta.is_file(), "{path} is not a file");
        ensure!(
            meta.len() <= MAX_FILE,
            "{path} is too large: {} bytes, max {MAX_FILE}",
            meta.len()
        );
        let bytes = std::fs::read(&full).with_context(|| format!("read {path}"))?;
        let Ok(text) = String::from_utf8(bytes) else {
            bail!("{path} is not a text file");
        };
        excerpt(&text, start, max_bytes)
    }
}

/// The lines of `text` from line `start` (from 1) that fit in `max_bytes`, and a
/// note about where they are unless that is everything.
fn excerpt(text: &str, start: usize, max_bytes: usize) -> Result<String> {
    let total = text.lines().count();
    if total == 0 {
        return Ok("[empty file]".to_owned());
    }
    ensure!(
        (1..=total).contains(&start),
        "start_line {start} is out of range: the file has {total} lines"
    );
    let mut out = String::new();
    let mut end = start - 1;
    let mut cut = "";
    for line in text.lines().skip(start - 1) {
        if out.len() + line.len() > max_bytes {
            // Always return something, or the model could never get past this line.
            if out.is_empty() {
                let fits = (0..=max_bytes).rev().find(|&n| line.is_char_boundary(n));
                out = format!("{}\n", &line[..fits.unwrap_or(0)]);
                end += 1;
                cut = ", cut off because the line is too long";
            }
            break;
        }
        out.push_str(line);
        out.push('\n');
        end += 1;
    }
    if start > 1 || end < total || !cut.is_empty() {
        out.push_str(&format!("[lines {start}-{end} of {total}{cut}"));
        if end < total {
            out.push_str(&format!("; for more, use start_line {}", end + 1));
        }
        out.push(']');
    }
    Ok(out.trim_end_matches('\n').to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A new folder with `root/a.txt`, and `secret.txt` next to `root`.
    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tools-{}-{name}", std::process::id()));
        std::fs::create_dir_all(dir.join("root/sub")).unwrap();
        std::fs::create_dir_all(dir.join("root-other")).unwrap();
        std::fs::write(dir.join("root/a.txt"), "one\ntwo\nthree\n").unwrap();
        std::fs::write(dir.join("root/binary"), [0xff, 0xfe, 0]).unwrap();
        std::fs::write(dir.join("secret.txt"), "secret").unwrap();
        std::fs::write(dir.join("root-other/b.txt"), "secret").unwrap();
        dir
    }

    fn call(path: &str) -> Call {
        let text = format!(
            "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">{path}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
        );
        Call::parse(&text).unwrap()
    }

    #[test]
    fn parses_calls() {
        let text = "<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a \"b\"\n.txt</atem:parameter>\n<atem:parameter name=\"start_line\">7</atem:parameter>\n</atem:invoke>";
        let call = Call::parse(text).unwrap();
        assert_eq!(call.name, "read_file");
        assert_eq!(call.arg("path"), Some("a \"b\"\n.txt"));
        assert_eq!(call.arg("start_line"), Some("7"));
        assert!(Call::parse("read a.txt please").is_err());
        assert!(Call::parse("<atem:invoke name=\"x\"><atem:parameter name=\"path\">a").is_err());
    }

    #[test]
    fn reads_only_inside_the_folder() {
        let dir = folder("inside");
        let files = Files::new(&dir.join("root")).unwrap();
        let read = |path: &str| files.run(&call(path), 1000);
        assert_eq!(read("a.txt").unwrap(), "one\ntwo\nthree");
        assert_eq!(read("sub/../a.txt").unwrap(), "one\ntwo\nthree");
        std::os::unix::fs::symlink(dir.join("secret.txt"), dir.join("root/link")).unwrap();
        let absolute = dir.join("secret.txt");
        for path in [
            "../secret.txt",
            "../root-other/b.txt",
            "link",
            absolute.to_str().unwrap(),
            "missing",
        ] {
            let error = read(path).unwrap_err().to_string();
            assert!(error.contains("no such file"), "{path}: {error}");
        }
        assert!(read("sub").unwrap_err().to_string().contains("not a file"));
        assert!(
            read("binary")
                .unwrap_err()
                .to_string()
                .contains("not a text")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn returns_long_files_in_parts() {
        let text = "one\ntwo\nthree\n";
        assert_eq!(
            excerpt(text, 1, 7).unwrap(),
            "one\ntwo\n[lines 1-2 of 3; for more, use start_line 3]"
        );
        assert_eq!(excerpt(text, 3, 7).unwrap(), "three\n[lines 3-3 of 3]");
        assert!(excerpt(text, 0, 7).is_err());
        assert!(excerpt(text, 4, 7).is_err());
        assert_eq!(excerpt("", 1, 7).unwrap(), "[empty file]");
        // Cut between characters, not inside one.
        assert!(
            excerpt("ééé\nx", 1, 3)
                .unwrap()
                .starts_with("é\n[lines 1-1 of 2, cut")
        );
    }
}
