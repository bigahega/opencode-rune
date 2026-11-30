//! Evaluation helpers for small static host JS snippets (`@opencode/plugin`, `I18n` cache,
//! `Askpass` wrapper) inside a live PsychoScript [`HostCtx`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use rune_psychoscript::psychoscript::{Compiled, HostCtx, Runtime, Val};
use rune_psychoscript::{JsError, JsResult};

/// Cached compiled PsychoScript programs keyed by static source pointer and length.
static COMPILED: Mutex<BTreeMap<(usize, usize), Arc<Compiled>>> = Mutex::new(BTreeMap::new());

/// Compiles static JS `source` once per process and returns its cached [`Compiled`] artifact.
pub fn compile(source: &'static str) -> JsResult<Arc<Compiled>> {
    let key = (source.as_ptr() as usize, source.len());
    if let Some(hit) = COMPILED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
        .cloned()
    {
        return Ok(hit);
    }
    let compiled = Runtime::make()
        .compile(source)
        .map(Arc::new)
        .map_err(JsError::from)?;
    COMPILED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(key, compiled.clone());
    Ok(compiled)
}

/// Evaluates JS module snippet `source` (named `name` in stack traces) inside `ctx`.
pub fn eval(ctx: &mut HostCtx<'_>, name: &str, source: &str) -> JsResult<Val> {
    ctx.eval_module(source, name)
        .map_err(|err| JsError::runtime(ctx.format_val(err)))
}

/// Evaluates a JS factory snippet `source` (returning a function) and immediately calls it with `args`.
pub fn eval_call(ctx: &mut HostCtx<'_>, name: &str, source: &str, args: &[Val]) -> JsResult<Val> {
    let factory = eval(ctx, name, source)?;
    crate::js::call_fn_val(ctx, factory, Val::UNDEFINED, args)
}
