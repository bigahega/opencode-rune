//! One PsychoScript VM: sandboxed globals (`task`, `console`, `require`), `@rune/ui`,
//! `@rune/signal`, `@opencode/ui`, `@opencode/plugin`, host bindings, and the loaded entry module.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use psychoscript::{Clock, FnHandle, HostCtx, Limits, Runtime, Session, Val, ValHandle};
use rustc_hash::FxHashMap;

use crate::error::{JsError, JsResult};
use crate::handle::{GarbageQueue, JsFn, JsObj, PinOwner};
use crate::require::ModuleLoader;
use crate::sources::Compiled;
use crate::task::{self, Sched};
use crate::ui::host::{HostNode, install_host_nodes};
use crate::ui::nodes::install_builtins;
use crate::ui::props::PropKeys;
use crate::ui::view::{view_handler, view_memo};
use crate::workers::Shared;
use crate::{Completer, Data, ErrorKind, LogLevel, ScriptError};

const PRELUDE: &str = include_str!("prelude.js");

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn empty_program() -> Option<&'static psychoscript::Compiled> {
    static EMPTY: OnceLock<Option<psychoscript::Compiled>> = OnceLock::new();
    EMPTY
        .get_or_init(|| Runtime::make().compile("return undefined;").ok())
        .as_ref()
}

pub(crate) struct Vm {
    pub(crate) session: RefCell<Session>,
    pub(crate) id: u64,
    pub(crate) module: RefCell<Option<ValHandle>>,
    pub(crate) view: ValHandle,
    pub(crate) keys: Rc<PropKeys>,
    pub(crate) garbage: GarbageQueue,
    pub(crate) templates: Rc<RefCell<crate::ui::Templates>>,
    signals: Rc<RefCell<FxHashMap<String, FnHandle>>>,
    run_task: FnHandle,
}

/// Host registration context passed to [`ScriptOptions::setup`](crate::ScriptOptions::setup).
pub struct Host<'a> {
    session: &'a mut Session,
    shared: &'a Arc<Shared>,
    modules: &'a Rc<RefCell<FxHashMap<String, ValHandle>>>,
    signals: &'a Rc<RefCell<FxHashMap<String, FnHandle>>>,
    prelude_signal: FnHandle,
    prelude_script_signal: FnHandle,
    prelude_async: FnHandle,
}

impl Host<'_> {
    /// Borrows the underlying [`Session`].
    pub fn session(&mut self) -> &mut Session {
        self.session
    }

    /// Borrows the live [`HostCtx`] for building JS objects, functions, and reading values.
    pub fn ctx(&mut self) -> HostCtx<'_> {
        self.session.ctx()
    }

    /// Registers a module so `require(name)` returns `value` (e.g. `"@opencode/plugin"`, `"@app/sessions"`).
    pub fn register_module(&mut self, name: &str, value: Val) {
        let handle = self.session.pin_val(value);
        if let Some(old) = self.modules.borrow_mut().insert(name.to_owned(), handle) {
            self.session.unpin_val(old);
        }
    }

    /// Returns a previously registered module's value (e.g. `"@rune/ui"`).
    pub fn get_module(&self, name: &str) -> Option<Val> {
        let h = self.modules.borrow().get(name).copied()?;
        Some(self.session.get_val(h))
    }

    /// Sets a global variable in this VM.
    pub fn global(&mut self, name: &str, value: Val) {
        self.session.set_global(name, value);
    }

    /// Creates a host `Signal` (`Connect`, `Once`, `Wait`) fired via [`Script::fire`](crate::Script::fire).
    pub fn signal(&mut self, name: &str) -> JsResult<Val> {
        let pair = self.session.call_fn(self.prelude_signal, &[])?;
        let mut ctx = self.session.ctx();
        let sig_k = ctx.key("signal");
        let fire_k = ctx.key("fire");
        let sig = ctx
            .obj_get(pair, sig_k)
            .ok_or_else(|| JsError::runtime("prelude signal missing"))?;
        let fire_val = ctx
            .obj_get(pair, fire_k)
            .ok_or_else(|| JsError::runtime("prelude signal fire missing"))?;
        let fire = ctx
            .pin_fn(fire_val)
            .ok_or_else(|| JsError::runtime("prelude signal fire not callable"))?;
        if let Some(old) = self.signals.borrow_mut().insert(name.to_owned(), fire) {
            ctx.unpin_fn(old);
        }
        Ok(sig)
    }

    /// Returns the `scriptSignal()` constructor function (`require("@rune/signal").new`).
    pub fn script_signal(&self) -> Val {
        self.session.get_fn(self.prelude_script_signal)
    }

    /// Creates a JS function returning a native `Promise` settled when `start` finishes its [`Completer`].
    pub fn async_function(
        &mut self,
        name: &str,
        start: impl Fn(&mut HostCtx<'_>, Vec<Val>, Completer) -> JsResult<()> + 'static,
    ) -> JsResult<Val> {
        let shared = self.shared.clone();
        let submit = {
            let mut ctx = self.session.ctx();
            ctx.new_local_fn(name, move |ctx, args| {
                let Some(resolve) = ctx.pin_fn(args.get(0)) else {
                    return Err(ctx.type_error("async submit missing resolve"));
                };
                let Some(reject) = ctx.pin_fn(args.get(1)) else {
                    ctx.unpin_fn(resolve);
                    return Err(ctx.type_error("async submit missing reject"));
                };
                let arr = args.get(2);
                let len = ctx.array_len(arr).unwrap_or(0);
                let mut user_args = Vec::with_capacity(len);
                for i in 0..len {
                    user_args.push(ctx.array_get(arr, i).unwrap_or(Val::UNDEFINED));
                }
                let done = shared.job();
                let job_id = done.id;
                ctx.with_user_data_mut::<Sched, _>(|s| s.register_job(job_id, resolve, reject));
                if let Err(err) = start(ctx, user_args, done) {
                    if let Some(Some((r, j))) =
                        ctx.with_user_data_mut::<Sched, _>(|s| s.cancel_job(job_id))
                    {
                        ctx.unpin_fn(r);
                        ctx.unpin_fn(j);
                    }
                    return Err(err.to_val(ctx));
                }
                Ok(Val::UNDEFINED)
            })
        };
        let name_val = self.session.ctx().new_str(name);
        let wrapped = self
            .session
            .call_fn(self.prelude_async, &[submit, name_val])?;
        Ok(wrapped)
    }
}

pub(crate) struct Setup<'a> {
    pub(crate) shared: &'a Arc<Shared>,
    pub(crate) memory_limit: usize,
    pub(crate) nodes: &'a [HostNode],
    pub(crate) host: Option<&'a crate::options::SetupFn>,
    pub(crate) log: Rc<dyn Fn(LogLevel, String)>,
}

/// Prewarmed VM state before script files are loaded (reusable across hot reloads).
pub(crate) struct Base {
    session: Session,
    id: u64,
    view: ValHandle,
    keys: Rc<PropKeys>,
    garbage: GarbageQueue,
    modules: Rc<RefCell<FxHashMap<String, ValHandle>>>,
    signals: Rc<RefCell<FxHashMap<String, FnHandle>>>,
    run_task: FnHandle,
}

impl Base {
    pub(crate) fn new(setup: Setup<'_>) -> Result<Base, ScriptError> {
        let rt = Runtime::make().limits(Limits {
            clock: Clock::ThreadCpu,
            max_heap_bytes: Some(setup.memory_limit as u64),
            ..Default::default()
        });
        let boot = match empty_program() {
            Some(c) => psychoscript::Code::Compiled(c),
            None => psychoscript::Code::Source("return undefined;"),
        };
        let mut session = rt.session(boot).map_err(|outcome| {
            let msg = match outcome.result {
                Err(d) => d.message_lossy(),
                Ok(_) => "failed to start PsychoScript session".to_owned(),
            };
            ScriptError::new(ErrorKind::Runtime, msg)
        })?;

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let garbage: GarbageQueue = Rc::default();
        session.set_user_data(PinOwner {
            vm_id: id,
            garbage: Rc::downgrade(&garbage),
        });
        session.set_user_data(Sched::new(setup.shared.clone(), 0.0));

        let keys = Rc::new(PropKeys::new(&mut session.ctx()));

        let prelude_factory = session.eval_module(PRELUDE, "=rune-psychoscript")?;
        let bridge = task::build_host_bridge(&mut session.ctx(), setup.log.clone());
        let prelude = session.call_val(prelude_factory, Val::UNDEFINED, &[bridge])?;

        let (task_val, console_val, sig_fn, script_sig_fn, async_fn, run_task_fn, plugin_mod) = {
            let mut ctx = session.ctx();
            let get = |ctx: &mut HostCtx<'_>, k: &str| {
                let key = ctx.key(k);
                ctx.obj_get(prelude, key).unwrap_or(Val::UNDEFINED)
            };
            let task_val = get(&mut ctx, "task");
            let console_val = get(&mut ctx, "console");
            let sig_val = get(&mut ctx, "signal");
            let script_sig_val = get(&mut ctx, "scriptSignal");
            let async_val = get(&mut ctx, "asyncFn");
            let run_task_val = get(&mut ctx, "runTask");
            let plugin_mod = get(&mut ctx, "pluginModule");
            (
                task_val,
                console_val,
                ctx.pin_fn(sig_val)
                    .ok_or_else(|| ScriptError::new(ErrorKind::Runtime, "prelude.signal missing"))?,
                ctx.pin_fn(script_sig_val).ok_or_else(|| {
                    ScriptError::new(ErrorKind::Runtime, "prelude.scriptSignal missing")
                })?,
                ctx.pin_fn(async_val).ok_or_else(|| {
                    ScriptError::new(ErrorKind::Runtime, "prelude.asyncFn missing")
                })?,
                ctx.pin_fn(run_task_val).ok_or_else(|| {
                    ScriptError::new(ErrorKind::Runtime, "prelude.runTask missing")
                })?,
                plugin_mod,
            )
        };

        session.set_global("task", task_val);
        session.set_global("console", console_val);

        let modules: Rc<RefCell<FxHashMap<String, ValHandle>>> = Rc::default();
        let signals: Rc<RefCell<FxHashMap<String, FnHandle>>> = Rc::default();

        let view = {
            let mut ctx = session.ctx();
            let signal_mod = ctx.new_object(1);
            let k_new = ctx.key("new");
            let ssf = ctx.get_fn(script_sig_fn);
            ctx.obj_push_new(signal_mod, k_new, ssf);

            let ui_mod = ctx.new_object(16 + setup.nodes.len());
            install_builtins(&mut ctx, ui_mod);
            install_host_nodes(&mut ctx, ui_mod, setup.nodes);

            let view_obj = ctx.new_object(4);
            let memo_fn = ctx.new_local_fn("Memo", view_memo);
            let handler_fn = ctx.new_local_fn("Handler", view_handler);
            let k_memo = ctx.key("Memo");
            let k_handler = ctx.key("Handler");
            ctx.obj_push_new(view_obj, k_memo, memo_fn);
            ctx.obj_push_new(view_obj, k_handler, handler_fn);
            ctx.obj_push_new(view_obj, keys.dark, Val::bool(false));
            ctx.obj_push_new(view_obj, keys.reduced_motion, Val::bool(false));

            let mut m = modules.borrow_mut();
            m.insert("@rune/signal".to_owned(), ctx.pin_val(signal_mod));
            let ui_pin = ctx.pin_val(ui_mod);
            m.insert("@rune/ui".to_owned(), ui_pin);
            m.insert("@opencode/ui".to_owned(), ctx.pin_val(ui_mod));
            m.insert("@opencode/plugin".to_owned(), ctx.pin_val(plugin_mod));

            ctx.pin_val(view_obj)
        };

        if let Some(host_setup) = setup.host {
            let mut host = Host {
                session: &mut session,
                shared: setup.shared,
                modules: &modules,
                signals: &signals,
                prelude_signal: sig_fn,
                prelude_script_signal: script_sig_fn,
                prelude_async: async_fn,
            };
            host_setup(&mut host)?;
        }

        Ok(Base {
            session,
            id,
            view,
            keys,
            garbage,
            modules,
            signals,
            run_task: run_task_fn,
        })
    }
}

impl Vm {
    pub(crate) fn new(
        base: Base,
        compiled: &Rc<Compiled>,
        clock: f64,
    ) -> Result<(Vm, Rc<ModuleLoader>), ScriptError> {
        let Base {
            mut session,
            id,
            view,
            keys,
            garbage,
            modules,
            signals,
            run_task,
        } = base;
        session.with_user_data_mut::<Sched, _>(|s| s.set_clock(clock));
        let loader = ModuleLoader::new(compiled.clone(), modules);
        let root_require = loader.make_require(&mut session.ctx(), compiled.entry.clone());
        session.set_global("require", root_require);
        let vm = Vm {
            session: RefCell::new(session),
            id,
            module: RefCell::new(None),
            view,
            keys,
            garbage,
            templates: Rc::default(),
            signals,
            run_task,
        };
        Ok((vm, loader))
    }

    /// Accepts what `init.js` returned: an exports object or a single `render` function.
    pub(crate) fn set_module(&self, val: Val) -> Result<(), ScriptError> {
        let mut session = self.session.borrow_mut();
        let mut ctx = session.ctx();
        let obj = if ctx.is_fn(val) {
            let o = ctx.new_object(1);
            let k = ctx.key("render");
            ctx.obj_push_new(o, k, val);
            o
        } else if ctx.is_object(val) {
            val
        } else {
            return Err(ScriptError::new(
                ErrorKind::Missing,
                format!(
                    "the entry module must return an object of functions or a render function, not a {}",
                    ctx.type_name(val)
                ),
            ));
        };
        let handle = ctx.pin_val(obj);
        *self.module.borrow_mut() = Some(handle);
        Ok(())
    }

    pub(crate) fn module_val(&self, session: &Session) -> Val {
        self.module
            .borrow()
            .map_or(Val::UNDEFINED, |h| session.get_val(h))
    }

    pub(crate) fn module_obj(&self) -> Option<JsObj> {
        let handle = (*self.module.borrow())?;
        let mut session = self.session.borrow_mut();
        let v = session.get_val(handle);
        let pin = session.pin_val(v);
        Some(JsObj::from_pinned(pin, self.id, Rc::downgrade(&self.garbage)))
    }

    pub(crate) fn export_fn(&self, session: &mut Session, name: &str) -> Option<Val> {
        let mod_val = self.module_val(session);
        let mut ctx = session.ctx();
        let k = ctx.key(name);
        let v = ctx.obj_get(mod_val, k)?;
        ctx.is_fn(v).then_some(v)
    }

    /// Releases any pinned JS slots queued by dropped `JsVal` / `JsObj` / `JsFn` / `Callback` handles.
    pub(crate) fn collect_pins(&self, session: &mut Session) {
        let slots = std::mem::take(&mut *self.garbage.borrow_mut());
        for raw in slots {
            session.unpin_slot(raw);
        }
    }

    /// Fires host signal `name` with `args`.
    pub(crate) fn fire(&self, session: &mut Session, name: &str, args: &[Data]) -> Result<bool, ScriptError> {
        let Some(fire_fn) = self.signals.borrow().get(name).copied() else {
            return Ok(false);
        };
        let js_args: Vec<Val> = {
            let mut ctx = session.ctx();
            args.iter().map(|a| a.to_val(&mut ctx)).collect()
        };
        session.call_fn(fire_fn, &js_args)?;
        Ok(true)
    }

    /// Runs `func` via `prelude.runTask(func, argsArr)` so throws and rejected Promises log to `Sched::errors`.
    pub(crate) fn spawn_task(&self, session: &mut Session, func: Val, args: &[Val]) -> Result<(), ScriptError> {
        let arr = {
            let mut ctx = session.ctx();
            let a = ctx.new_array(args.len());
            for &v in args {
                ctx.array_push(a, v);
            }
            a
        };
        session.call_fn(self.run_task, &[func, arr])?;
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn pin_fn(&self, session: &mut Session, v: Val) -> Option<JsFn> {
        let h = session.pin_fn(v)?;
        Some(JsFn::from_pinned(h, self.id, Rc::downgrade(&self.garbage)))
    }
}
