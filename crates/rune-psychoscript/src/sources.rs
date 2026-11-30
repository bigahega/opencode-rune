//! [`Sources`] and [`Compiled`]: a script's in-memory files, validated off the UI thread so a
//! reload with a syntax error keeps the running VM intact.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::{ErrorKind, ScriptError};

/// The default file a script starts from.
pub const ENTRY: &str = "init.js";

/// A script's files by `/`-separated path relative to its folder (`init.js`, `views/row.js`, `data.json`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sources {
    files: BTreeMap<String, Arc<str>>,
    folder: Option<String>,
    entry: Option<String>,
}

impl Sources {
    pub fn new() -> Self {
        Sources::default()
    }

    /// One file, `init.js`.
    pub fn single(source: impl Into<Arc<str>>) -> Self {
        Sources::new().with(ENTRY, source)
    }

    /// Adds or replaces the file at `path` (`/`-separated, relative to the script's folder).
    pub fn with(mut self, path: impl AsRef<str>, source: impl Into<Arc<str>>) -> Self {
        self.insert(path, source);
        self
    }

    /// Adds or replaces the file at `path`.
    pub fn insert(&mut self, path: impl AsRef<str>, source: impl Into<Arc<str>>) {
        self.files.insert(normalize(path.as_ref()), source.into());
    }

    /// The module the script starts from, [`ENTRY`] (`init.js`) unless set.
    pub fn entry(mut self, path: impl AsRef<str>) -> Self {
        self.entry = Some(normalize(path.as_ref()));
        self
    }

    /// The module the script starts from.
    pub fn entry_path(&self) -> &str {
        self.entry.as_deref().unwrap_or(ENTRY)
    }

    /// The script folder's own name.
    pub fn folder(mut self, name: impl Into<String>) -> Self {
        self.folder = Some(name.into());
        self
    }

    /// Reads every `.js` and `.json` file under `dir`, recursively.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_dir(dir: impl AsRef<std::path::Path>) -> std::io::Result<Self> {
        fn walk(root: &std::path::Path, dir: &std::path::Path, out: &mut Sources) -> std::io::Result<()> {
            for entry in std::fs::read_dir(dir)? {
                let path = entry?.path();
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                if path.is_dir() {
                    walk(root, &path, out)?;
                } else if (name.ends_with(".js") || name.ends_with(".json"))
                    && let Ok(rel) = path.strip_prefix(root)
                {
                    let rel: Vec<_> = rel
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy().into_owned())
                        .collect();
                    out.insert(rel.join("/"), std::fs::read_to_string(&path)?);
                }
            }
            Ok(())
        }
        let dir = dir.as_ref();
        let mut out = Sources::new();
        out.folder = dir.file_name().map(|n| n.to_string_lossy().into_owned());
        walk(dir, dir, &mut out)?;
        Ok(out)
    }

    /// The source text at `path`.
    pub fn get(&self, path: &str) -> Option<&str> {
        self.files.get(path).map(|s| &**s)
    }

    /// Every file's path, sorted.
    pub fn paths(&self) -> impl Iterator<Item = &str> {
        self.files.keys().map(String::as_str)
    }

    /// Validates every `.js` file (syntax check via PsychoScript's parser/compiler) and prepares
    /// [`Compiled`]. Runs safely on any thread.
    pub fn compile(&self) -> Result<Compiled, ScriptError> {
        self.compile_reusing(None)
    }

    /// Like [`Sources::compile`], reusing validation for unchanged modules from `previous`.
    pub fn compile_from(&self, previous: &Compiled) -> Result<Compiled, ScriptError> {
        self.compile_reusing(Some(previous))
    }

    fn compile_reusing(&self, previous: Option<&Compiled>) -> Result<Compiled, ScriptError> {
        let entry = self.entry_path();
        if !self.files.contains_key(entry) {
            return Err(ScriptError::new(
                ErrorKind::Missing,
                format!("the script has no {entry}"),
            ));
        }
        let rt = psychoscript::Runtime::make();
        let mut modules = BTreeMap::new();
        let mut json_files = BTreeMap::new();
        for (path, source) in &self.files {
            if path.ends_with(".json") {
                json_files.insert(path.clone(), source.clone());
                continue;
            }
            if !path.ends_with(".js") {
                continue;
            }
            if let Some(same) = previous
                .and_then(|p| p.modules.get(path))
                .filter(|m| &m.source == source)
            {
                modules.insert(path.clone(), same.clone());
                continue;
            }
            let wrapped = wrap_module_source(source);
            rt.compile(&wrapped).map_err(|diag| {
                let mut e = ScriptError::from(diag);
                e.kind = ErrorKind::Syntax;
                e.message = format!("{path}: {}", e.message);
                e
            })?;
            modules.insert(
                path.clone(),
                Module {
                    source: source.clone(),
                    wrapped: wrapped.into(),
                },
            );
        }
        Ok(Compiled {
            modules,
            json_files,
            folder: self.folder.clone(),
            entry: entry.to_owned(),
        })
    }
}

/// Wraps a module body in a CommonJS-compatible function expression so both `return exports;`
/// and `module.exports = ...;` work, with a lexically-scoped `require`.
pub(crate) fn wrap_module_source(source: &str) -> String {
    let mut out = String::with_capacity(source.len() + 64);
    out.push_str("return (function(require, module, exports) {
");
    out.push_str(source);
    out.push_str("
});");
    out
}

/// Syntax-validated script modules ready to load into a VM.
#[derive(Clone, Debug)]
pub struct Compiled {
    modules: BTreeMap<String, Module>,
    json_files: BTreeMap<String, Arc<str>>,
    pub(crate) folder: Option<String>,
    pub(crate) entry: String,
}

#[derive(Clone, Debug)]
pub(crate) struct Module {
    pub(crate) source: Arc<str>,
    pub(crate) wrapped: Arc<str>,
}

impl Compiled {
    /// The script folder's name, if known.
    pub fn folder(&self) -> Option<&str> {
        self.folder.as_deref()
    }

    pub(crate) fn module(&self, path: &str) -> Option<&Module> {
        self.modules.get(path)
    }

    pub(crate) fn json(&self, path: &str) -> Option<&str> {
        self.json_files.get(path).map(|s| &**s)
    }
}

pub(crate) fn normalize(path: &str) -> String {
    path.replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_owned()
}
