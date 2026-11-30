//! Ergonomic GC-rooted JS handle types ([`JsVal`], [`JsFn`], [`JsObj`]) and the zero-copy
//! [`Record`] object builder, replacing `mlua::{Lua, Table, Function, Value, RegistryKey}`.

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use psychoscript::{FnHandle, HostCtx, Key, Session, Val, ValHandle};

use crate::Data;

/// Direct alias for a live PsychoScript session (replaces `mlua::Lua` at top level).
pub type JsRuntime = Session;

/// Direct alias for a borrowed VM context inside host functions.
pub type JsCtx<'a> = HostCtx<'a>;

/// Shared per-VM queue of unpinned slot indices released when handles drop.
pub(crate) type GarbageQueue = Rc<RefCell<Vec<u32>>>;

/// Tracks a pinned VM slot; dropping the last clone queues the slot for release on the next VM entry.
pub(crate) struct PinGuard {
    slot: u32,
    vm_id: u64,
    garbage: Weak<RefCell<Vec<u32>>>,
}

impl PinGuard {
    pub(crate) fn new(slot: u32, vm_id: u64, garbage: Weak<RefCell<Vec<u32>>>) -> Rc<Self> {
        Rc::new(PinGuard {
            slot,
            vm_id,
            garbage,
        })
    }

    pub(crate) fn vm_id(&self) -> u64 {
        self.vm_id
    }
}

impl Drop for PinGuard {
    fn drop(&mut self) {
        if let Some(q) = self.garbage.upgrade() {
            q.borrow_mut().push(self.slot);
        }
    }
}

/// Per-VM metadata stored in `Session` user data so `HostCtx` can mint auto-unpinning [`JsVal`] / [`JsFn`] / [`JsObj`].
#[derive(Clone)]
pub(crate) struct PinOwner {
    pub(crate) vm_id: u64,
    pub(crate) garbage: Weak<RefCell<Vec<u32>>>,
}

/// A GC-rooted, reference-counted handle to an arbitrary JS value (replaces `mlua::RegistryKey` / `mlua::Value`).
#[derive(Clone)]
pub struct JsVal {
    handle: ValHandle,
    guard: Rc<PinGuard>,
}

impl JsVal {
    /// Pins `val` inside `ctx`'s active VM so it stays rooted until the last clone of [`JsVal`] drops.
    pub fn pin(ctx: &mut HostCtx<'_>, val: Val) -> Option<Self> {
        let owner = ctx.get_user_data::<PinOwner>()?;
        let handle = ctx.pin_val(val);
        Some(JsVal {
            handle,
            guard: PinGuard::new(handle.raw(), owner.vm_id, owner.garbage),
        })
    }

    /// The VM id this handle belongs to.
    pub fn vm_id(&self) -> u64 {
        self.guard.vm_id()
    }

    /// Underlying raw [`ValHandle`].
    pub fn handle(&self) -> ValHandle {
        self.handle
    }

    /// Reads the live [`Val`] from `ctx`.
    pub fn val(&self, ctx: &HostCtx<'_>) -> Val {
        ctx.get_val(self.handle)
    }

    /// Reads the live [`Val`] from `session`.
    pub fn val_in(&self, session: &Session) -> Val {
        session.get_val(self.handle)
    }
}

/// A GC-rooted, reference-counted handle to a JS object (replaces `mlua::Table`).
#[derive(Clone)]
pub struct JsObj {
    handle: ValHandle,
    guard: Rc<PinGuard>,
}

impl JsObj {
    /// Pins an object [`Val`] inside `ctx`'s active VM. Returns `None` if `val` is not an object.
    pub fn pin(ctx: &mut HostCtx<'_>, val: Val) -> Option<Self> {
        if !val.is_obj_ref() {
            return None;
        }
        let owner = ctx.get_user_data::<PinOwner>()?;
        let handle = ctx.pin_val(val);
        Some(JsObj {
            handle,
            guard: PinGuard::new(handle.raw(), owner.vm_id, owner.garbage),
        })
    }

    pub(crate) fn from_pinned(handle: ValHandle, vm_id: u64, garbage: Weak<RefCell<Vec<u32>>>) -> Self {
        JsObj {
            handle,
            guard: PinGuard::new(handle.raw(), vm_id, garbage),
        }
    }

    /// The VM id this handle belongs to.
    pub fn vm_id(&self) -> u64 {
        self.guard.vm_id()
    }

    /// Underlying raw [`ValHandle`].
    pub fn handle(&self) -> ValHandle {
        self.handle
    }

    /// Reads the live object [`Val`] from `ctx`.
    pub fn val(&self, ctx: &HostCtx<'_>) -> Val {
        ctx.get_val(self.handle)
    }

    /// Reads the live object [`Val`] from `session`.
    pub fn val_in(&self, session: &Session) -> Val {
        session.get_val(self.handle)
    }

    /// Reads an own property by name.
    pub fn get(&self, ctx: &mut HostCtx<'_>, name: &str) -> Option<Val> {
        let key = ctx.key(name);
        let obj = ctx.get_val(self.handle);
        ctx.obj_get(obj, key)
    }

    /// Sets an own property by name.
    pub fn set(&self, ctx: &mut HostCtx<'_>, name: &str, val: Val) {
        let key = ctx.key(name);
        let obj = ctx.get_val(self.handle);
        ctx.obj_set(obj, key, val);
    }

    /// Reads and pins a callable property as a [`JsFn`].
    pub fn get_fn(&self, ctx: &mut HostCtx<'_>, name: &str) -> Option<JsFn> {
        let v = self.get(ctx, name)?;
        JsFn::pin(ctx, v)
    }

    /// Reads an own string property.
    pub fn get_str(&self, ctx: &mut HostCtx<'_>, name: &str) -> Option<String> {
        let v = self.get(ctx, name)?;
        ctx.to_string_lossy(v)
    }

    /// Reads an own numeric property.
    pub fn get_f64(&self, ctx: &mut HostCtx<'_>, name: &str) -> Option<f64> {
        self.get(ctx, name).and_then(Val::as_f64)
    }

    /// Reads an own boolean property.
    pub fn get_bool(&self, ctx: &mut HostCtx<'_>, name: &str) -> Option<bool> {
        self.get(ctx, name).and_then(Val::as_bool)
    }
}

/// A GC-rooted, reference-counted handle to a callable JS function (replaces `mlua::Function`).
#[derive(Clone)]
pub struct JsFn {
    handle: FnHandle,
    guard: Rc<PinGuard>,
}

impl JsFn {
    /// Pins a callable [`Val`] inside `ctx`'s active VM. Returns `None` if `val` is not callable.
    pub fn pin(ctx: &mut HostCtx<'_>, val: Val) -> Option<Self> {
        let owner = ctx.get_user_data::<PinOwner>()?;
        let handle = ctx.pin_fn(val)?;
        Some(JsFn {
            handle,
            guard: PinGuard::new(handle.raw(), owner.vm_id, owner.garbage),
        })
    }

    pub(crate) fn from_pinned(handle: FnHandle, vm_id: u64, garbage: Weak<RefCell<Vec<u32>>>) -> Self {
        JsFn {
            handle,
            guard: PinGuard::new(handle.raw(), vm_id, garbage),
        }
    }

    /// The VM id this function belongs to.
    pub fn vm_id(&self) -> u64 {
        self.guard.vm_id()
    }

    /// Underlying raw [`FnHandle`].
    pub fn handle(&self) -> FnHandle {
        self.handle
    }

    /// Reads the live callable [`Val`] from `ctx`.
    pub fn val(&self, ctx: &HostCtx<'_>) -> Val {
        ctx.get_fn(self.handle)
    }

    /// Reads the live callable [`Val`] from `session`.
    pub fn val_in(&self, session: &Session) -> Val {
        session.get_fn(self.handle)
    }
}

/// Zero-copy JS object builder over [`HostCtx`] (replaces `opencode_plugin_runtime::luau::Record`).
pub struct Record<'a, 'ctx> {
    ctx: &'a mut HostCtx<'ctx>,
    obj: Val,
}

impl<'a, 'ctx> Record<'a, 'ctx> {
    /// Builds a plain JS object with `capacity` pre-reserved property slots.
    pub fn build(ctx: &'a mut HostCtx<'ctx>, capacity: usize, fill: impl FnOnce(&mut Record<'_, 'ctx>)) -> Val {
        let obj = ctx.new_object(capacity);
        let mut rec = Record { ctx, obj };
        fill(&mut rec);
        rec.obj
    }

    /// Borrows the underlying [`HostCtx`].
    pub fn ctx(&mut self) -> &mut HostCtx<'ctx> {
        self.ctx
    }

    /// Sets a property using a pre-interned [`Key`].
    #[inline]
    pub fn key_val(&mut self, key: Key, val: Val) -> &mut Self {
        self.ctx.obj_set(self.obj, key, val);
        self
    }

    /// Sets a string property.
    #[inline]
    pub fn str(&mut self, name: &str, value: &str) -> &mut Self {
        let k = self.ctx.key(name);
        let v = self.ctx.new_str(value);
        self.ctx.obj_set(self.obj, k, v);
        self
    }

    /// Sets a string property when `Some`.
    #[inline]
    pub fn opt_str(&mut self, name: &str, value: Option<&str>) -> &mut Self {
        if let Some(v) = value {
            self.str(name, v);
        }
        self
    }

    /// Sets a numeric property.
    #[inline]
    pub fn num(&mut self, name: &str, value: f64) -> &mut Self {
        let k = self.ctx.key(name);
        self.ctx.obj_set(self.obj, k, Val::num(value));
        self
    }

    /// Sets an integer property.
    #[inline]
    pub fn int(&mut self, name: &str, value: i64) -> &mut Self {
        let k = self.ctx.key(name);
        self.ctx.obj_set(self.obj, k, Val::from(value));
        self
    }

    /// Sets a boolean property.
    #[inline]
    pub fn bool(&mut self, name: &str, value: bool) -> &mut Self {
        let k = self.ctx.key(name);
        self.ctx.obj_set(self.obj, k, Val::bool(value));
        self
    }

    /// Sets an arbitrary [`Val`] property.
    #[inline]
    pub fn val(&mut self, name: &str, value: Val) -> &mut Self {
        let k = self.ctx.key(name);
        self.ctx.obj_set(self.obj, k, value);
        self
    }

    /// Sets a `Uint8Array` property.
    #[inline]
    pub fn bytes(&mut self, name: &str, bytes: &[u8]) -> &mut Self {
        let k = self.ctx.key(name);
        let v = self.ctx.new_bytes(bytes);
        self.ctx.obj_set(self.obj, k, v);
        self
    }

    /// Sets a [`Data`] property.
    #[inline]
    pub fn data(&mut self, name: &str, data: &Data) -> &mut Self {
        let k = self.ctx.key(name);
        let v = data.to_val(self.ctx);
        self.ctx.obj_set(self.obj, k, v);
        self
    }

    /// Sets a nested object built by `fill`.
    pub fn record(&mut self, name: &str, capacity: usize, fill: impl FnOnce(&mut Record<'_, 'ctx>)) -> &mut Self {
        let k = self.ctx.key(name);
        let child = Record::build(self.ctx, capacity, fill);
        self.ctx.obj_set(self.obj, k, child);
        self
    }

    /// Sets a nested array built by `fill`.
    pub fn array(&mut self, name: &str, capacity: usize, fill: impl FnOnce(&mut HostCtx<'ctx>, Val)) -> &mut Self {
        let k = self.ctx.key(name);
        let arr = self.ctx.new_array(capacity);
        fill(self.ctx, arr);
        self.ctx.obj_set(self.obj, k, arr);
        self
    }

    /// Returns the constructed object [`Val`].
    pub fn finish(self) -> Val {
        self.obj
    }
}
