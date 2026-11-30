//! Auxiliary-window JS callback trampoline: routes UI event handlers (`onPress`, `onChange`,
//! `onHover`, `onMiddlePress`, `onSubmit`, `onScroll`, `onKey`, `onSelect`, `onContextMenu`,
//! `onVisibleRows`, pointer/key surface handlers, and virtualized `renderRow`) from a floating
//! auxiliary window back onto the owning parent window's `App` via `parent.update(...)` +
//! `cx::enter(parent_app)`, with zero overhead on main-window renders.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use opencode_plugin_runtime::js::{HostCtx, JsError, JsFn, JsObj, JsResult, JsVal, Val};
use rune::{AppHandle, Tx};
use rune_psychoscript::Script;

use crate::App;
use crate::plugin_host::{cx, requests};

type WindowKey = (Rc<str>, String);
type UiEntries = Rc<Vec<(String, JsFn)>>;

struct DispatchedCall {
    plugin_id: Rc<str>,
    vm_id: u64,
    func: JsFn,
    args: Vec<JsVal>,
}

thread_local! {
    /// UI-thread queue of auxiliary-window JS callbacks waiting to execute on the parent `App`,
    /// keyed by `(plugin_id, window_id)` so cached `view.Memo`/`ui.each` callbacks survive reopen.
    static DISPATCH_QUEUE: RefCell<HashMap<WindowKey, Vec<DispatchedCall>>> = RefCell::new(HashMap::new());
    /// Active `@rune/ui` wrap nesting depth per VM id.
    static WRAP_DEPTH: RefCell<HashMap<u64, usize>> = RefCell::new(HashMap::new());
}

fn inc_depth(vm_id: u64) -> usize {
    WRAP_DEPTH.with(|m| {
        let mut map = m.borrow_mut();
        let entry = map.entry(vm_id).or_insert(0);
        let prev = *entry;
        *entry = prev + 1;
        prev
    })
}

fn dec_depth(vm_id: u64) -> usize {
    WRAP_DEPTH.with(|m| {
        let mut map = m.borrow_mut();
        let next = map.get_mut(&vm_id).map_or(0, |d| {
            *d = d.saturating_sub(1);
            *d
        });
        if next == 0 {
            map.remove(&vm_id);
        }
        next
    })
}

/// Drops any queued callbacks for a closed, reopened, or reaped auxiliary window.
pub(super) fn clear_dispatched(plugin_id: &str, window_id: &str) {
    let key = (Rc::<str>::from(plugin_id), window_id.to_owned());
    DISPATCH_QUEUE.with(|q| {
        q.borrow_mut().remove(&key);
    });
}

/// Psychoscript JS helper that constructs wrapped `@rune/ui` constructors routing every callback
/// prop through `dispatch(fn, ...args)` and every `renderRow` through the Rust depth-guarded
/// `wrapRow`. Skips non-node helpers (`each`, `hex`) and forwards any number of arguments via
/// JS rest parameters.
const WRAP_UI_JS: &str = r#"
return (function(ui, dispatch, wrapRow) {
  const SKIP_KEYS = {
    each: true,
    hex: true,
  };
  const CB_KEYS = {
    onPress: true,
    onMiddlePress: true,
    onHover: true,
    onChange: true,
    onSubmit: true,
    onScroll: true,
    onKey: true,
    onSelect: true,
    onContextMenu: true,
    onDragStart: true,
    onDragEnd: true,
    onDragOver: true,
    onDrop: true,
    onResize: true,
    onVisibleRows: true,
    onPointerDown: true,
    onPointerMove: true,
    onPointerUp: true,
    onKeyDown: true,
    onKeyUp: true,
  };
  function isPlainObj(v) {
    return v !== null && typeof v === "object" && !Array.isArray(v);
  }
  function wrapProps(tbl) {
    const keys = Object.keys(tbl);
    let needs = false;
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      if ((CB_KEYS[k] || k === "renderRow") && typeof tbl[k] === "function") {
        needs = true;
        break;
      }
    }
    if (!needs) {
      return tbl;
    }
    const copy = {};
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      const v = tbl[k];
      if (CB_KEYS[k] && typeof v === "function") {
        const origCb = v;
        copy[k] = function(...args) {
          return dispatch(origCb, ...args);
        };
      } else if (k === "renderRow" && typeof v === "function") {
        copy[k] = wrapRow(v);
      } else {
        copy[k] = v;
      }
    }
    return copy;
  }
  const wrapped = {};
  const uiKeys = Object.keys(ui);
  for (let i = 0; i < uiKeys.length; i++) {
    const k = uiKeys[i];
    const orig = ui[k];
    if (typeof orig === "function" && !SKIP_KEYS[k]) {
      wrapped[k] = function(...args) {
        const n = args.length;
        if (n === 0) {
          return orig();
        }
        let changed = false;
        let out = null;
        for (let j = 0; j < n; j++) {
          const a = args[j];
          if (isPlainObj(a)) {
            const w = wrapProps(a);
            if (w !== a) {
              if (!changed) {
                out = args.slice();
                changed = true;
              }
              out[j] = w;
            }
          }
        }
        return changed ? orig(...out) : orig(...args);
      };
    }
  }
  return wrapped;
});
"#;

fn get_ui_module(ctx: &mut HostCtx<'_>) -> Option<Val> {
    let req = ctx.get_global("require")?;
    let name = ctx.new_str("@rune/ui");
    let ui = ctx.call_fn_val(req, Val::UNDEFINED, &[name]).ok()?;
    ctx.is_object(ui).then_some(ui)
}

fn apply_ui_entries(ctx: &mut HostCtx<'_>, ui: Val, entries: &[(String, JsFn)]) {
    for (k, f) in entries {
        let key = ctx.key(k);
        let val = f.val(ctx);
        ctx.obj_set(ui, key, val);
    }
}

/// Executes `f` while temporarily wrapping `@rune/ui` in `script` so all callback props built
/// during an auxiliary window render dispatch onto `parent_app` instead of the aux display shell.
pub(super) fn with_ui_trampoline<R>(
    script: &Script,
    plugin_id: Rc<str>,
    window_id: String,
    vm_id: u64,
    parent_app: Option<AppHandle<App>>,
    f: impl FnOnce() -> R,
) -> R {
    let Some(parent) = parent_app else {
        return f();
    };
    let prev_depth = inc_depth(vm_id);
    let saved: Option<UiEntries> = if prev_depth == 0 {
        script
            .with_ctx(|ctx: &mut HostCtx<'_>| -> JsResult<Option<UiEntries>> {
                let Some(ui) = get_ui_module(ctx) else {
                    return Ok(None);
                };
                let mut raw_orig = Vec::new();
                ctx.obj_for_each(ui, |k, v| {
                    if ctx.is_fn(v) && !matches!(k, "each" | "hex") {
                        raw_orig.push((k.to_owned(), v));
                    }
                });
                let mut orig_entries = Vec::with_capacity(raw_orig.len());
                for (k, v) in raw_orig {
                    if let Some(pinned) = JsFn::pin(ctx, v) {
                        orig_entries.push((k, pinned));
                    }
                }
                let saved = Rc::new(orig_entries);
                let wrapped_entries: Rc<RefCell<Vec<(String, JsFn)>>> = Rc::new(RefCell::new(Vec::new()));

                let p_id = plugin_id.clone();
                let w_id = window_id.clone();
                let dispatch = ctx.new_local_fn("aux_windows.dispatch", move |ctx, args| {
                    let Some(func) = JsFn::pin(ctx, args.get(0)) else {
                        return Ok(Val::UNDEFINED);
                    };
                    let mut rest = Vec::with_capacity(args.len().saturating_sub(1));
                    for i in 1..args.len() {
                        if let Some(pinned) = JsVal::pin(ctx, args.get(i)) {
                            rest.push(pinned);
                        }
                    }
                    let queue_key = (p_id.clone(), w_id.clone());
                    DISPATCH_QUEUE.with(|q| {
                        q.borrow_mut().entry(queue_key).or_default().push(DispatchedCall {
                            plugin_id: p_id.clone(),
                            vm_id,
                            func,
                            args: rest,
                        });
                    });
                    let p = parent.clone();
                    let drain_p = p_id.to_string();
                    let drain_w = w_id.clone();
                    p.update(move |parent_app: &mut App, tx: &mut Tx| {
                        drain_dispatched(parent_app, &drain_p, &drain_w, tx);
                    });
                    Ok(Val::UNDEFINED)
                });

                let row_ui = JsObj::pin(ctx, ui)
                    .ok_or_else(|| JsError::runtime("aux_windows: @rune/ui is not an object"))?;
                let row_saved = saved.clone();
                let row_wrapped = wrapped_entries.clone();
                let wrap_row = ctx.new_local_fn("aux_windows.wrapRow", move |ctx, args| {
                    let Some(orig_row) = JsFn::pin(ctx, args.get(0)) else {
                        return Err(ctx.type_error("renderRow must be a function"));
                    };
                    let ui = row_ui.clone();
                    let saved = row_saved.clone();
                    let wrapped = row_wrapped.clone();
                    let wrapped_row = ctx.new_local_fn("aux_windows.renderRow", move |ctx, args| {
                        struct DepthGuard {
                            vm_id: u64,
                            active: bool,
                        }
                        impl Drop for DepthGuard {
                            fn drop(&mut self) {
                                if self.active {
                                    let _ = dec_depth(self.vm_id);
                                }
                            }
                        }
                        let mut guard = DepthGuard { vm_id, active: true };
                        let ui_val = ui.val(ctx);
                        if inc_depth(vm_id) == 0 {
                            apply_ui_entries(ctx, ui_val, &wrapped.borrow());
                        }
                        let call_args: Vec<Val> = (0..args.len()).map(|i| args.get(i)).collect();
                        let orig_val = orig_row.val(ctx);
                        let result = ctx.call_fn_val(orig_val, Val::UNDEFINED, &call_args);
                        guard.active = false;
                        if dec_depth(vm_id) == 0 {
                            apply_ui_entries(ctx, ui_val, &saved);
                        }
                        result
                    });
                    Ok(wrapped_row)
                });

                let wrapped_tbl = opencode_plugin_runtime::chunk::eval_call(
                    ctx,
                    "=aux_windows.trampoline",
                    WRAP_UI_JS,
                    &[ui, dispatch, wrap_row],
                )?;
                let mut raw_wrapped = Vec::new();
                ctx.obj_for_each(wrapped_tbl, |k, v| {
                    if ctx.is_fn(v) {
                        raw_wrapped.push((k.to_owned(), v));
                    }
                });
                let mut built = Vec::with_capacity(raw_wrapped.len());
                for (k, w) in raw_wrapped {
                    if let Some(pinned) = JsFn::pin(ctx, w) {
                        let key = ctx.key(&k);
                        ctx.obj_set(ui, key, w);
                        built.push((k, pinned));
                    }
                }
                *wrapped_entries.borrow_mut() = built;
                Ok(Some(saved))
            })
            .and_then(Result::ok)
            .flatten()
    } else {
        None
    };

    struct Restore<'a> {
        script: &'a Script,
        vm_id: u64,
        saved: Option<UiEntries>,
    }
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            let next = dec_depth(self.vm_id);
            if next == 0
                && let Some(saved) = self.saved.take()
            {
                let _ = self.script.with_ctx(|ctx: &mut HostCtx<'_>| {
                    if let Some(ui) = get_ui_module(ctx) {
                        apply_ui_entries(ctx, ui, &saved);
                    }
                });
            }
        }
    }
    let _guard = Restore { script, vm_id, saved };
    f()
}

/// Executes queued auxiliary-window JS callbacks against the owning parent `App`.
pub(super) fn drain_dispatched(app: &mut App, plugin_id: &str, window_id: &str, tx: &mut Tx) {
    let key = (Rc::<str>::from(plugin_id), window_id.to_owned());
    let calls = DISPATCH_QUEUE.with(|q| q.borrow_mut().remove(&key).unwrap_or_default());
    if calls.is_empty() {
        return;
    }
    let mut ran = false;
    for call in calls {
        // Verify the auxiliary window is still open and owned by this plugin + VM.
        let live_window = app
            .kernel
            .slots
            .get(&super::AUX_MANAGER)
            .entries
            .get(&key)
            .is_some_and(|e| e.vm_id == Some(call.vm_id) && e.phase.is_open());
        if !live_window {
            continue;
        }
        let Some(i) = app.plugins.find(&call.plugin_id) else {
            continue;
        };
        let plugin = &app.plugins.list[i];
        let Some(script) = plugin.adopted_script() else {
            continue;
        };
        if script.vm_id() != Some(call.vm_id) {
            continue;
        }
        let call_args = call.args;
        drop(cx::enter(app, || {
            script.spawn_fn_with(&call.func, |ctx| call_args.iter().map(|v| v.val(ctx)).collect(), Some(&mut *tx))
        }));
        ran = true;
    }
    if ran {
        requests::carry_out(app, tx);
        let _ = super::sync_renders(app, tx);
        crate::plugin_host::bump();
        tx.instant();
    }
}
