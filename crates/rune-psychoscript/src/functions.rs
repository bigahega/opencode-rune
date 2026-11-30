//! Running pinned JS functions ([`JsFn`]) held by the host: rendering surfaces, spawning tasks,
//! and evaluating synchronous queries under the same watchdog, metrics, and error handling.

use std::time::Duration;

use psychoscript::{HostCtx, Val};
use rune::{El, Tx};

use crate::card::{error_card, row_error};
use crate::handle::{JsFn, JsObj};
use crate::script::{Inner, LogLevel, Reload};
use crate::sources::{Compiled, Sources};
use crate::ui::props;
use crate::ui::rows::Spec;
use crate::ui::view::{mix, mix_salt};
use crate::ui::{Callback, attach, top, unwrap_handle, with_frame};
use crate::{Data, ErrorKind, Script, ScriptError};

impl Script {
    /// Monotonic version bumped whenever script code runs or reloads.
    pub fn version(&self) -> u64 {
        self.inner.version.get()
    }

    /// Process-unique id of the running VM, or `None` if stopped.
    pub fn vm_id(&self) -> Option<u64> {
        self.inner.vm().map(|vm| vm.id)
    }

    /// Whether this VM's session is currently borrowed on the active call stack (re-entry guard).
    pub fn is_entered(&self) -> bool {
        self.inner
            .vm()
            .is_some_and(|vm| vm.session.try_borrow_mut().is_err())
    }

    /// The exports object returned by the entry module.
    pub fn module(&self) -> Option<JsObj> {
        self.inner.vm().and_then(|vm| vm.module_obj())
    }

    /// Renders `f(view, ...args)`, memoized as `id` on `version`. Shows an error card on failure.
    pub fn render_fn<S: 'static>(
        &self,
        id: &str,
        version: u64,
        dark: bool,
        f: &JsFn,
        args: &[Data],
    ) -> El {
        self.render_fn_with::<S>(id, version, dark, f, |ctx| {
            args.iter().map(|a| a.to_val(ctx)).collect()
        })
    }

    /// Renders `f(view, ...args)` with custom zero-copy JS argument construction, memoized by `(id, version)`.
    pub fn render_fn_with<S: 'static>(
        &self,
        id: &str,
        version: u64,
        dark: bool,
        f: &JsFn,
        build_args: impl Fn(&mut HostCtx<'_>) -> Vec<Val>,
    ) -> El {
        let i = &self.inner;
        i.dark.set(dark);
        let id = format!("{}{id}", i.prefix);
        let salt = mix_salt(i.salt.get(), dark, i.effective_reduced_motion());
        rune::memo::memo_with_hash(id.clone(), mix(version, salt), || {
            i.render_with::<S>(dark, f, &build_args).key(id)
        })
    }

    /// Renders `f(view, ...args)` uncached, returning `Result<El, ScriptError>`.
    pub fn try_render_fn<S: 'static>(
        &self,
        dark: bool,
        f: &JsFn,
        args: &[Data],
    ) -> Result<El, ScriptError> {
        self.try_render_fn_with::<S>(dark, f, |ctx| args.iter().map(|a| a.to_val(ctx)).collect())
    }

    /// Renders `f(view, ...args)` uncached with custom zero-copy JS argument construction.
    pub fn try_render_fn_with<S: 'static>(
        &self,
        dark: bool,
        f: &JsFn,
        build_args: impl FnOnce(&mut HostCtx<'_>) -> Vec<Val>,
    ) -> Result<El, ScriptError> {
        let i = &self.inner;
        i.dark.set(dark);
        i.try_render_with::<S>(dark, f, build_args)
    }

    /// Runs `f(...args)` as a task (async-safe, errors logged, drains microtasks & defers).
    pub fn spawn_fn(
        &self,
        f: &JsFn,
        args: &[Data],
        tx: Option<&mut Tx>,
    ) -> Result<(), ScriptError> {
        self.spawn_fn_with(f, |ctx| args.iter().map(|a| a.to_val(ctx)).collect(), tx)
    }

    /// Runs `f(...args)` as a task with custom zero-copy JS argument construction.
    pub fn spawn_fn_with(
        &self,
        f: &JsFn,
        build_args: impl FnOnce(&mut HostCtx<'_>) -> Vec<Val>,
        tx: Option<&mut Tx>,
    ) -> Result<(), ScriptError> {
        let handle = f.handle();
        let vm_id = f.vm_id();
        let ran = self.inner.enter(tx, |vm, session| {
            if vm.id != vm_id {
                return Err(ScriptError::new(ErrorKind::Missing, "function belongs to a previous VM"));
            }
            let js_args = build_args(&mut session.ctx());
            let fn_val = session.get_fn(handle);
            vm.spawn_task(session, fn_val, &js_args)
        });
        ran.unwrap_or_else(|| Err(self.inner.not_running()))
    }

    /// Evaluates `f(...args)` synchronously without bumping script version, returning [`Data`].
    pub fn eval_fn(&self, f: &JsFn, args: &[Data]) -> Result<Data, ScriptError> {
        self.eval_fn_with(
            f,
            |ctx| args.iter().map(|a| a.to_val(ctx)).collect(),
            |ctx, val| Data::from_val(ctx, val),
        )
    }

    /// Evaluates `f(...args)` synchronously with custom zero-copy argument builder and result reader.
    pub fn eval_fn_with<R>(
        &self,
        f: &JsFn,
        build_args: impl FnOnce(&mut HostCtx<'_>) -> Vec<Val>,
        read_out: impl FnOnce(&mut HostCtx<'_>, Val) -> R,
    ) -> Result<R, ScriptError> {
        let Some(vm) = self.inner.vm() else {
            return Err(self.inner.not_running());
        };
        if vm.id != f.vm_id() {
            return Err(ScriptError::new(ErrorKind::Missing, "function belongs to a previous VM"));
        }
        let handle = f.handle();
        let Some(out) = self.inner.try_timed(&vm, |_, session| -> Result<R, ScriptError> {
            let js_args = build_args(&mut session.ctx());
            let val = session.call_fn(handle, &js_args)?;
            Ok(read_out(&mut session.ctx(), val))
        }) else {
            return Err(ScriptError::new(
                ErrorKind::Runtime,
                "cannot re-enter active plugin VM synchronously",
            ));
        };
        self.inner.note_schedule(&vm);
        out.inspect_err(|e| self.inner.log(LogLevel::Error, &e.message))
    }

    /// Pre-builds a spare VM base ahead of an upcoming hot reload.
    pub fn prewarm(&self) {
        self.inner.prewarm();
    }

    /// Reloads using `Compiled` sources validated off the UI thread.
    pub fn reload_compiled(
        &self,
        sources: Sources,
        compiled: Compiled,
        compile: Duration,
    ) -> Result<Reload, ScriptError> {
        let mut report = self
            .inner
            .swap(compiled)
            .inspect_err(|e| self.inner.log(LogLevel::Error, &e.message))?;
        report.compile = compile;
        *self.inner.sources.borrow_mut() = sources;
        self.inner.note_reload(report);
        Ok(report)
    }
}

impl Inner {
    pub(crate) fn not_running(&self) -> ScriptError {
        self.failed
            .borrow()
            .clone()
            .unwrap_or_else(|| ScriptError::new(ErrorKind::Missing, "not running"))
    }

    pub(crate) fn around_write<S: 'static>(
        &self,
        s: &mut S,
        tx: Option<&mut Tx>,
        f: impl FnOnce(Option<&mut Tx>),
    ) {
        let Some(hook) = self.options.around.clone() else {
            return f(tx);
        };
        let mut f = Some(f);
        hook(s, tx, &mut |tx| {
            if let Some(f) = f.take() {
                f(tx);
            }
        });
    }

    pub(crate) fn around_read<S: 'static, R>(&self, s: &S, f: impl FnOnce() -> R) -> Option<R> {
        let Some(hook) = self.options.around_read.clone() else {
            return Some(f());
        };
        let (mut f, mut out) = (Some(f), None);
        hook(s, &mut || {
            if let Some(f) = f.take() {
                out = Some(f());
            }
        });
        out
    }

    fn render_with<S: 'static>(
        &self,
        dark: bool,
        f: &JsFn,
        build_args: impl FnOnce(&mut HostCtx<'_>) -> Vec<Val>,
    ) -> El {
        self.try_render_with::<S>(dark, f, build_args).unwrap_or_else(|err| {
            let palette = self.palette.borrow().clone();
            error_card(&err.message, &palette, dark, attach::<S>(), self.weak.clone())
        })
    }

    fn try_render_with<S: 'static>(
        &self,
        dark: bool,
        f: &JsFn,
        build_args: impl FnOnce(&mut HostCtx<'_>) -> Vec<Val>,
    ) -> Result<El, ScriptError> {
        if let Some(err) = self.failed.borrow().as_ref() {
            return Err(err.clone());
        }
        let Some(vm) = self.vm() else {
            return Err(ScriptError::new(ErrorKind::Missing, "the script isn't running"));
        };
        if vm.id != f.vm_id() {
            return Err(ScriptError::new(ErrorKind::Missing, "function belongs to a previous VM"));
        }
        let reduced_motion = self.effective_reduced_motion();
        let env = self.env(&vm, dark, reduced_motion);
        let handle = f.handle();
        let built = with_frame(attach::<S>(), env.clone(), || {
            self.timed(&vm, |vm, session| -> Result<El, ScriptError> {
                let view_val = session.get_val(vm.view);
                let mut call_args;
                {
                    let mut ctx = session.ctx();
                    ctx.obj_set(view_val, vm.keys.dark, Val::bool(dark));
                    ctx.obj_set(view_val, vm.keys.reduced_motion, Val::bool(reduced_motion));
                    let extra = build_args(&mut ctx);
                    call_args = Vec::with_capacity(1 + extra.len());
                    call_args.push(view_val);
                    call_args.extend(extra);
                }
                let out = session.call_fn(handle, &call_args)?;
                take_root(&session.ctx(), &vm.keys, out)
            })
        });
        let mut m = self.metrics.get();
        m.renders += 1;
        self.metrics.set(m);
        self.note_schedule(&vm);
        if env.memo_failed.get() {
            self.salt.set(self.salt.get().wrapping_add(1));
        }
        built.inspect_err(|err| {
            self.log(LogLevel::Error, &err.message);
            self.salt.set(self.salt.get().wrapping_add(1));
        })
    }

    /// Calls `renderRow(i)` with 0-based index `i`.
    pub(crate) fn row<S: 'static>(&self, spec: &Spec, i: usize) -> El {
        let Some(vm) = self.vm().filter(|vm| vm.id == spec.render.vm) else {
            return rune::el();
        };
        let env = self.env(&vm, spec.dark, spec.reduced_motion);
        let f_handle = spec.render.func;
        let built = with_frame(attach::<S>(), env.clone(), || {
            self.timed(&vm, |vm, session| -> Result<El, ScriptError> {
                let view_val = session.get_val(vm.view);
                {
                    let mut ctx = session.ctx();
                    ctx.obj_set(view_val, vm.keys.dark, Val::bool(spec.dark));
                    ctx.obj_set(view_val, vm.keys.reduced_motion, Val::bool(spec.reduced_motion));
                }
                let out = session.call_fn(f_handle, &[Val::from(i)])?;
                take_root(&session.ctx(), &vm.keys, out)
            })
        });
        let mut m = self.metrics.get();
        m.rows += 1;
        self.metrics.set(m);
        self.note_schedule(&vm);
        if env.memo_failed.get() {
            self.salt.set(self.salt.get().wrapping_add(1));
        }
        built.unwrap_or_else(|err| {
            self.log(LogLevel::Error, &err.message);
            row_error(&err.message)
        })
    }

    /// Calls `rowKey(i)` with 0-based index `i`.
    pub(crate) fn row_key(&self, cb: &Callback, i: usize) -> String {
        let Some(vm) = self.vm().filter(|vm| vm.id == cb.vm) else {
            return i.to_string();
        };
        let f_handle = cb.func;
        self.timed(&vm, |_, session| match session.call_fn(f_handle, &[Val::from(i)]) {
            Ok(v) => {
                let ctx = session.ctx();
                if let Some(s) = ctx.to_string_lossy(v) {
                    s
                } else if let Some(n) = v.as_f64() {
                    props::format_num(n)
                } else {
                    i.to_string()
                }
            }
            Err(_) => i.to_string(),
        })
    }
}

pub(crate) fn take_root(
    ctx: &HostCtx<'_>,
    keys: &props::PropKeys,
    out: Val,
) -> Result<El, ScriptError> {
    if out.is_nullish() {
        return Ok(rune::el());
    }
    if let Some(handle) = unwrap_handle(ctx, keys.el_handle, out) {
        return top(|f| f.take(handle))
            .unwrap_or_else(|| Err("no render in progress".into()))
            .map_err(|msg| ScriptError::new(ErrorKind::Runtime, msg));
    }
    Err(ScriptError::new(
        ErrorKind::Runtime,
        format!("a render function must return a ui node, not a {}", ctx.type_name(out)),
    ))
}
