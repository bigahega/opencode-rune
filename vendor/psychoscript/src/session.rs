//! Persistent VM sessions and zero-copy synchronous host callbacks for low-latency embedders.
//!
//! A [`Session`] keeps a live VM across repeated calls into guest functions ([`Session::call_fn`]),
//! and [`HostFunction::direct`](crate::HostFunction::direct) lets synchronous host functions read
//! and build VM values directly through [`HostCtx`] without deep-copying through [`HostValue`](crate::HostValue).

use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rustc_hash::FxHashMap;

use crate::object::{ACCESSOR, DEFAULT_FLAGS, ENUMERABLE, FROZEN, Kind, SPARSE};
use crate::run;
use crate::runtime::ProgramOptions;
use crate::strings::Atom;
use crate::value::Value;
use crate::vm::Vm;
use crate::{Code, Diagnostic, DiagnosticKind, HostFunction, Limits, Outcome, Runtime};

/// Largest integer exactly representable in IEEE 754 f64 (2^53 - 1).
const MAX_SAFE_INT: f64 = 9_007_199_254_740_991.0;

static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

type LocalDirectFn = dyn Fn(&mut HostCtx<'_>, DirectArgs<'_>) -> Result<Val, Val>;

#[derive(Default)]
struct SessionStore {
    local_fns: Vec<Rc<LocalDirectFn>>,
    user_data: FxHashMap<TypeId, Rc<RefCell<Box<dyn Any>>>>,
}

thread_local! {
    static SESSION_STORES: RefCell<FxHashMap<u64, SessionStore>> = RefCell::new(FxHashMap::default());
}

fn alloc_session_store() -> u64 {
    let id = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
    SESSION_STORES.with(|m| {
        m.borrow_mut().insert(id, SessionStore::default());
    });
    id
}

fn drop_session_store(id: u64) {
    if id != 0 {
        let _ = SESSION_STORES.try_with(|m| {
            m.borrow_mut().remove(&id);
        });
    }
}

fn store_local_fn(session_id: u64, f: Rc<LocalDirectFn>) -> Option<usize> {
    if session_id == 0 {
        return None;
    }
    SESSION_STORES.with(|m| {
        let mut map = m.borrow_mut();
        let store = map.get_mut(&session_id)?;
        let idx = store.local_fns.len();
        store.local_fns.push(f);
        Some(idx)
    })
}

fn get_local_fn(session_id: u64, idx: usize) -> Option<Rc<LocalDirectFn>> {
    SESSION_STORES.with(|m| {
        m.borrow()
            .get(&session_id)
            .and_then(|s| s.local_fns.get(idx))
            .cloned()
    })
}

fn store_set_user_data<T: 'static>(session_id: u64, val: T) {
    if session_id == 0 {
        return;
    }
    SESSION_STORES.with(|m| {
        if let Some(store) = m.borrow_mut().get_mut(&session_id) {
            store
                .user_data
                .insert(TypeId::of::<T>(), Rc::new(RefCell::new(Box::new(val))));
        }
    });
}

fn store_get_cell<T: 'static>(session_id: u64) -> Option<Rc<RefCell<Box<dyn Any>>>> {
    if session_id == 0 {
        return None;
    }
    SESSION_STORES.with(|m| {
        m.borrow()
            .get(&session_id)
            .and_then(|s| s.user_data.get(&TypeId::of::<T>()))
            .cloned()
    })
}

/// A lightweight, `Copy` handle to a JS value inside a live VM.
#[derive(Clone, Copy, Debug)]
pub struct Val(pub(crate) Value);

impl Val {
    pub const UNDEFINED: Val = Val(Value::Undef);
    pub const NULL: Val = Val(Value::Null);

    #[inline(always)]
    pub const fn bool(b: bool) -> Self {
        Val(Value::Bool(b))
    }

    #[inline(always)]
    pub const fn num(n: f64) -> Self {
        Val(Value::Num(n))
    }

    #[inline(always)]
    pub const fn is_undefined(self) -> bool {
        matches!(self.0, Value::Undef | Value::Uninit)
    }

    #[inline(always)]
    pub const fn is_null(self) -> bool {
        matches!(self.0, Value::Null)
    }

    #[inline(always)]
    pub const fn is_nullish(self) -> bool {
        matches!(self.0, Value::Undef | Value::Uninit | Value::Null)
    }

    #[inline(always)]
    pub const fn is_bool(self) -> bool {
        matches!(self.0, Value::Bool(_))
    }

    #[inline(always)]
    pub const fn is_num(self) -> bool {
        matches!(self.0, Value::Num(_))
    }

    #[inline(always)]
    pub const fn is_str(self) -> bool {
        matches!(self.0, Value::Str(_))
    }

    #[inline(always)]
    pub const fn is_obj_ref(self) -> bool {
        matches!(self.0, Value::Obj(_))
    }

    #[inline(always)]
    pub const fn as_bool(self) -> Option<bool> {
        match self.0 {
            Value::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn as_f64(self) -> Option<f64> {
        match self.0 {
            Value::Num(n) => Some(n),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn as_u32(self) -> Option<u32> {
        self.as_f64().map(|n| n as u32)
    }

    #[inline(always)]
    pub fn as_i32(self) -> Option<i32> {
        self.as_f64().map(|n| n as i32)
    }

    /// Returns the integer value when this is a finite whole number within IEEE 754 safe integer range.
    #[inline(always)]
    pub fn as_i64(self) -> Option<i64> {
        match self.0 {
            Value::Num(n) if n.is_finite() && n.fract() == 0.0 && n.abs() <= MAX_SAFE_INT => {
                Some(n as i64)
            }
            _ => None,
        }
    }
}

impl From<bool> for Val {
    #[inline(always)]
    fn from(b: bool) -> Self {
        Val::bool(b)
    }
}

impl From<f64> for Val {
    #[inline(always)]
    fn from(n: f64) -> Self {
        Val::num(n)
    }
}

impl From<u32> for Val {
    #[inline(always)]
    fn from(n: u32) -> Self {
        Val::num(n as f64)
    }
}

impl From<i32> for Val {
    #[inline(always)]
    fn from(n: i32) -> Self {
        Val::num(n as f64)
    }
}

impl From<i64> for Val {
    #[inline(always)]
    fn from(n: i64) -> Self {
        Val::num(n as f64)
    }
}

impl From<usize> for Val {
    #[inline(always)]
    fn from(n: usize) -> Self {
        Val::num(n as f64)
    }
}

/// A pre-interned property key for zero-allocation object reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key(pub(crate) Atom);

impl Key {
    #[inline(always)]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// A GC-rooted handle to a callable guest function inside a [`Session`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FnHandle(u32);

impl FnHandle {
    #[inline(always)]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// A GC-rooted handle to an arbitrary JS value inside a [`Session`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValHandle(u32);

impl ValHandle {
    #[inline(always)]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Borrowed arguments passed to a [`HostFunction::direct`](crate::HostFunction::direct) callback.
#[derive(Clone, Copy)]
pub struct DirectArgs<'a> {
    this: Value,
    args: &'a [Value],
}

impl<'a> DirectArgs<'a> {
    #[inline(always)]
    pub(crate) fn with_this(this: Value, args: &'a [Value]) -> Self {
        Self { this, args }
    }

    /// The `this` receiver of the call.
    #[inline(always)]
    pub fn this(&self) -> Val {
        Val(self.this)
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.args.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.args.is_empty()
    }

    /// The argument at `index`, or [`Val::UNDEFINED`] if out of range.
    #[inline(always)]
    pub fn get(&self, index: usize) -> Val {
        Val(self.args.get(index).copied().unwrap_or(Value::Undef))
    }
}

/// Borrowed view into a live VM for zero-copy value inspection and construction.
pub struct HostCtx<'a> {
    vm: &'a mut Vm,
}

impl<'a> HostCtx<'a> {
    #[inline(always)]
    pub(crate) fn new(vm: &'a mut Vm) -> Self {
        Self { vm }
    }

    /// Interns a property name once so repeated reads/writes avoid hashing strings.
    #[inline]
    pub fn key(&mut self, name: &str) -> Key {
        if !crate::strings::has_mark(name) {
            Key(self.vm.atoms.intern(name))
        } else {
            let carrier = crate::strings::external_text(name.to_owned());
            Key(self.vm.atoms.intern(&carrier))
        }
    }

    /// Returns the text of an interned [`Key`].
    #[inline(always)]
    pub fn key_name(&self, key: Key) -> &str {
        self.vm.atoms.text(key.0)
    }

    /// Whether `v` is a JS Array.
    #[inline(always)]
    pub fn is_array(&self, v: Val) -> bool {
        matches!(v.0, Value::Obj(id) if matches!(self.vm.heap[id as usize].kind, Kind::Array(_)))
    }

    /// Whether `v` is a non-null, non-array, non-callable, non-bytes JS object.
    #[inline(always)]
    pub fn is_object(&self, v: Val) -> bool {
        let Value::Obj(id) = v.0 else {
            return false;
        };
        let obj = &self.vm.heap[id as usize];
        !obj.is_callable() && !matches!(obj.kind, Kind::Array(_) | Kind::Bytes(_))
    }

    /// Whether `v` is a plain ordinary JS object (`{}`).
    #[inline(always)]
    pub fn is_plain_object(&self, v: Val) -> bool {
        matches!(v.0, Value::Obj(id) if matches!(self.vm.heap[id as usize].kind, Kind::Ordinary))
    }

    /// Whether `v` is a callable JS function.
    #[inline(always)]
    pub fn is_fn(&self, v: Val) -> bool {
        matches!(v.0, Value::Obj(id) if self.vm.heap[id as usize].is_callable())
    }

    /// Whether `v` is a `Uint8Array`, `Buffer`, `ArrayBuffer`, or other typed array.
    #[inline(always)]
    pub fn is_bytes(&self, v: Val) -> bool {
        matches!(v.0, Value::Obj(id) if matches!(self.vm.heap[id as usize].kind, Kind::Bytes(_)))
    }

    /// Human-readable JS type name of `v` for diagnostics.
    pub fn type_name(&self, v: Val) -> &'static str {
        match v.0 {
            Value::Undef | Value::Uninit => "undefined",
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Num(_) => "number",
            Value::Str(_) => "string",
            Value::Sym(_) => "symbol",
            Value::Big(_) => "bigint",
            Value::Obj(id) => {
                let obj = &self.vm.heap[id as usize];
                if obj.is_callable() {
                    "function"
                } else {
                    match &obj.kind {
                        Kind::Array(_) => "array",
                        Kind::Bytes(_) => "Uint8Array",
                        _ => "object",
                    }
                }
            }
        }
    }

    /// Returns the heap object id of `v`, if it is a heap object.
    #[inline(always)]
    pub fn obj_id(&self, v: Val) -> Option<u32> {
        match v.0 {
            Value::Obj(id) => Some(id),
            _ => None,
        }
    }

    /// Whether `v` is a frozen JS object (`Object.freeze(...)`).
    #[inline(always)]
    pub fn obj_is_frozen(&self, v: Val) -> bool {
        matches!(v.0, Value::Obj(id) if self.vm.heap[id as usize].flags & FROZEN != 0)
    }

    /// Borrows a JS string value directly as `&str` when it is well-formed UTF-8 without carrier marks.
    #[inline(always)]
    pub fn as_str(&self, v: Val) -> Option<&str> {
        let Value::Str(s) = v.0 else {
            return None;
        };
        let text = self.vm.text(s);
        if crate::strings::has_mark(text) {
            None
        } else {
            Some(text)
        }
    }

    /// Converts a JS string value to an owned UTF-8 `String` (decoding any carrier marks lossily).
    pub fn to_string_lossy(&self, v: Val) -> Option<String> {
        let Value::Str(s) = v.0 else {
            return None;
        };
        let text = self.vm.text(s);
        Some(crate::strings::host_text(text).into_owned())
    }

    /// Formats any JS value as a string (similar to `String(v)`) for logging.
    pub fn format_val(&mut self, v: Val) -> String {
        match v.0 {
            Value::Undef | Value::Uninit => "undefined".to_owned(),
            Value::Null => "null".to_owned(),
            Value::Bool(b) => if b { "true" } else { "false" }.to_owned(),
            Value::Num(n) => crate::value::num_to_string(n),
            Value::Str(s) => crate::strings::host_text(self.vm.text(s)).into_owned(),
            _ => self
                .vm
                .string_of(&v.0)
                .map(|s| crate::strings::host_text(self.vm.text(s)).into_owned())
                .unwrap_or_else(|_| self.type_name(v).to_owned()),
        }
    }

    /// Allocates a JS string directly in the VM's string arena.
    #[inline]
    pub fn new_str(&mut self, s: &str) -> Val {
        if !crate::strings::has_mark(s) {
            Val(self.vm.string_of_str(s))
        } else {
            Val(self
                .vm
                .string_val(crate::strings::external_text(s.to_owned())))
        }
    }

    /// Builds an object with its initial unique fields in one allocation (no repeated heap lookups).
    #[inline]
    pub fn new_object_with(&mut self, fields: &[(Key, Val)]) -> Val {
        let proto = self.vm.realm.object_proto;
        let mut items = Vec::with_capacity(fields.len());
        for &(k, v) in fields {
            items.push(crate::object::Prop::new(k.0, v.0, DEFAULT_FLAGS));
        }
        let mut obj = crate::object::Obj::new(Some(proto), Kind::Ordinary);
        obj.props = crate::object::Props::from_unique_items(items);
        let id = self.vm.alloc(obj);
        Val(Value::Obj(id))
    }

    /// Creates a plain JS object with property storage pre-reserved for `capacity` fields.
    #[inline]
    pub fn new_object(&mut self, capacity: usize) -> Val {
        let id = self.vm.new_object();
        if capacity > 0 {
            self.vm.heap[id as usize].props.reserve_exact(capacity);
        }
        Val(Value::Obj(id))
    }

    /// Appends a new unique property to a freshly created object (skips duplicate lookup).
    #[inline(always)]
    pub fn obj_push_new(&mut self, obj: Val, key: Key, val: Val) {
        if let Value::Obj(id) = obj.0 {
            self.vm.heap[id as usize]
                .props
                .push_new(key.0, val.0, DEFAULT_FLAGS);
        }
    }

    /// Sets a property on an object by pre-interned [`Key`].
    #[inline(always)]
    pub fn obj_set(&mut self, obj: Val, key: Key, val: Val) {
        if let Value::Obj(id) = obj.0 {
            self.vm.heap[id as usize]
                .props
                .insert(key.0, val.0, DEFAULT_FLAGS);
        }
    }

    /// Reads an own data property on an object by pre-interned [`Key`].
    #[inline(always)]
    pub fn obj_get(&self, obj: Val, key: Key) -> Option<Val> {
        let Value::Obj(id) = obj.0 else {
            return None;
        };
        self.vm.heap[id as usize].props.get(key.0).map(Val)
    }

    /// Reads an own numeric property on an object by pre-interned [`Key`].
    #[inline(always)]
    pub fn obj_get_f64(&self, obj: Val, key: Key) -> Option<f64> {
        self.obj_get(obj, key).and_then(Val::as_f64)
    }

    /// Reads an own string property on an object by pre-interned [`Key`].
    #[inline(always)]
    pub fn obj_get_str(&self, obj: Val, key: Key) -> Option<&str> {
        let v = self.obj_get(obj, key)?;
        self.as_str(v)
    }

    /// Visits every own enumerable data property of `obj` in insertion order.
    #[inline]
    pub fn obj_for_each(&self, obj: Val, mut f: impl FnMut(&str, Val)) -> bool {
        let Value::Obj(id) = obj.0 else {
            return false;
        };
        let props = &self.vm.heap[id as usize].props.items;
        for prop in props.iter() {
            if prop.flags & ENUMERABLE == 0 || prop.flags & ACCESSOR != 0 {
                continue;
            }
            let raw = self.vm.atoms.text(prop.key);
            if !crate::strings::has_mark(raw) {
                f(raw, Val(prop.value()));
            } else {
                let decoded = crate::strings::host_text(raw);
                f(&decoded, Val(prop.value()));
            }
        }
        true
    }

    /// Visits every own enumerable data property of `obj` in insertion order with its pre-interned [`Key`].
    #[inline]
    pub fn obj_for_each_key(&self, obj: Val, mut f: impl FnMut(Key, &str, Val)) -> bool {
        let Value::Obj(id) = obj.0 else {
            return false;
        };
        let props = &self.vm.heap[id as usize].props.items;
        for prop in props.iter() {
            if prop.flags & ENUMERABLE == 0 || prop.flags & ACCESSOR != 0 {
                continue;
            }
            let raw = self.vm.atoms.text(prop.key);
            if !crate::strings::has_mark(raw) {
                f(Key(prop.key), raw, Val(prop.value()));
            } else {
                let decoded = crate::strings::host_text(raw);
                f(Key(prop.key), &decoded, Val(prop.value()));
            }
        }
        true
    }

    /// Creates a dense JS array pre-allocated for `capacity` elements.
    #[inline]
    pub fn new_array(&mut self, capacity: usize) -> Val {
        Val(self.vm.new_array(Vec::with_capacity(capacity)))
    }

    /// Appends an element to a dense JS array.
    #[inline(always)]
    pub fn array_push(&mut self, arr: Val, val: Val) {
        if let Value::Obj(id) = arr.0
            && let Kind::Array(items) = &mut self.vm.heap[id as usize].kind
        {
            items.push(val.0);
        }
    }

    /// Returns the length of a dense JS array.
    #[inline(always)]
    pub fn array_len(&self, arr: Val) -> Option<usize> {
        let Value::Obj(id) = arr.0 else {
            return None;
        };
        let obj = &self.vm.heap[id as usize];
        if obj.flags & SPARSE != 0 {
            return None;
        }
        match &obj.kind {
            Kind::Array(items) => Some(items.len()),
            _ => None,
        }
    }

    /// Reads an element from a dense JS array without copying the array.
    #[inline(always)]
    pub fn array_get(&self, arr: Val, index: usize) -> Option<Val> {
        let Value::Obj(id) = arr.0 else {
            return None;
        };
        let obj = &self.vm.heap[id as usize];
        if obj.flags & SPARSE != 0 {
            return None;
        }
        match &obj.kind {
            Kind::Array(items) => items.get(index).copied().map(Val),
            _ => None,
        }
    }

    /// Calls `f` with each element of a dense JS array without allocating.
    #[inline]
    pub fn array_for_each(&self, arr: Val, mut f: impl FnMut(Val)) -> bool {
        let Value::Obj(id) = arr.0 else {
            return false;
        };
        let obj = &self.vm.heap[id as usize];
        if obj.flags & SPARSE != 0 {
            return false;
        }
        let Kind::Array(items) = &obj.kind else {
            return false;
        };
        for &item in items {
            f(Val(item));
        }
        true
    }

    /// Borrows the raw bytes of a `Uint8Array`, `Buffer`, `ArrayBuffer`, or other typed array.
    #[inline]
    pub fn as_bytes(&self, v: Val) -> Option<&[u8]> {
        let Value::Obj(id) = v.0 else {
            return None;
        };
        match &self.vm.heap[id as usize].kind {
            Kind::Bytes(b) => Some(b.data(self.vm)),
            _ => None,
        }
    }

    /// Creates a new `Uint8Array` holding a copy of `bytes`.
    #[inline]
    pub fn new_bytes(&mut self, bytes: &[u8]) -> Val {
        Val(crate::builtins::bytes::new_bytes(
            self.vm,
            bytes.to_vec(),
            false,
        ))
    }

    /// Wraps a synchronous direct [`HostFunction`] into a callable JS function value inside this VM.
    #[inline]
    pub fn new_direct_fn(&mut self, f: HostFunction) -> Val {
        Val(crate::host::wrap_direct(self.vm, f))
    }

    /// Wraps a thread-local (`!Send`) direct callback into a callable JS function owned by this [`Session`].
    pub fn new_local_fn<F>(&mut self, name: &str, f: F) -> Val
    where
        F: Fn(&mut HostCtx<'_>, DirectArgs<'_>) -> Result<Val, Val> + 'static,
    {
        let session_id = self.vm.session_id;
        let idx = store_local_fn(session_id, Rc::new(f));
        let hf = HostFunction::direct(move |ctx, args| {
            let Some(i) = idx else {
                return Err(ctx.error("local host function requires an active Session"));
            };
            let Some(func) = get_local_fn(session_id, i) else {
                return Err(ctx.error("session local host function is no longer alive"));
            };
            func(ctx, args)
        })
        .named(name);
        self.new_direct_fn(hf)
    }

    /// Calls a JS function value synchronously from inside a direct host function (re-entrant).
    #[inline]
    pub fn call_fn_val(&mut self, f: Val, this: Val, args: &[Val]) -> Result<Val, Val> {
        let mut cached = self.vm.native_proto.clone();
        self.vm
            .call_direct(&f.0, this.0, args, &mut cached)
            .map(|s| Val(s.get()))
            .map_err(|e| Val(e.get()))
    }

    fn alloc_pin(&mut self, v: Value) -> u32 {
        if let Some(idx) = self.vm.pinned_free.pop() {
            self.vm.pinned[idx as usize] = v;
            idx
        } else {
            let idx = self.vm.pinned.len() as u32;
            self.vm.pinned.push(v);
            idx
        }
    }

    fn free_pin(&mut self, idx: u32) {
        if let Some(slot) = self.vm.pinned.get_mut(idx as usize)
            && !matches!(*slot, Value::Undef)
        {
            *slot = Value::Undef;
            self.vm.pinned_free.push(idx);
        }
    }

    /// Pins a callable guest value so it stays rooted across GC cycles and can be invoked via [`Session::call_fn`].
    pub fn pin_fn(&mut self, v: Val) -> Option<FnHandle> {
        let Value::Obj(id) = v.0 else {
            return None;
        };
        if !self.vm.heap[id as usize].is_callable() {
            return None;
        }
        Some(FnHandle(self.alloc_pin(v.0)))
    }

    /// Reads the value of a pinned function handle.
    #[inline(always)]
    pub fn get_fn(&self, handle: FnHandle) -> Val {
        Val(self
            .vm
            .pinned
            .get(handle.0 as usize)
            .copied()
            .unwrap_or(Value::Undef))
    }

    /// Releases a previously pinned function handle so the GC can reclaim it.
    pub fn unpin_fn(&mut self, handle: FnHandle) {
        self.free_pin(handle.0);
    }

    /// Pins an arbitrary JS value so it stays rooted across GC cycles.
    pub fn pin_val(&mut self, v: Val) -> ValHandle {
        ValHandle(self.alloc_pin(v.0))
    }

    /// Reads a previously pinned JS value.
    #[inline(always)]
    pub fn get_val(&self, handle: ValHandle) -> Val {
        Val(self
            .vm
            .pinned
            .get(handle.0 as usize)
            .copied()
            .unwrap_or(Value::Undef))
    }

    /// Releases a previously pinned value handle so the GC can reclaim it.
    pub fn unpin_val(&mut self, handle: ValHandle) {
        self.free_pin(handle.0);
    }

    /// Sets or updates a global variable in this live VM (visible to both new and already-loaded modules).
    pub fn set_global(&mut self, name: &str, v: Val) {
        let atom = self.key(name).0;
        self.vm.global_map.insert(atom, v.0);
        for (i, &a) in self.vm.global_names.iter().enumerate() {
            if a == atom {
                self.vm.globals[i] = v.0;
            }
        }
    }

    /// Looks up a global variable by name.
    pub fn get_global(&mut self, name: &str) -> Option<Val> {
        let key = self.key(name);
        self.get_global_by_key(key)
    }

    /// Looks up a global variable by pre-interned [`Key`].
    #[inline]
    pub fn get_global_by_key(&self, key: Key) -> Option<Val> {
        if let Some(v) = self.vm.global_map.get(&key.0).copied() {
            return Some(Val(v));
        }
        self.vm
            .global_names
            .iter()
            .position(|&a| a == key.0)
            .and_then(|i| self.vm.globals.get(i).copied())
            .map(Val)
    }

    /// Compiles and executes `source` as a sub-module inside this live VM, returning its result.
    pub fn eval_module(&mut self, source: &str, name: &str) -> Result<Val, Val> {
        self.vm.eval_module_code(source, name).map(Val).map_err(Val)
    }

    /// Creates a JS `TypeError` value suitable for returning as `Err(ctx.type_error(...))`.
    #[cold]
    pub fn type_error(&mut self, msg: &str) -> Val {
        Val(self.vm.type_error(msg))
    }

    /// Creates a JS `Error` value suitable for returning as `Err(ctx.error(...))`.
    #[cold]
    pub fn error(&mut self, msg: &str) -> Val {
        let proto = self.vm.realm.error_proto;
        Val(self.vm.make_error(proto, msg))
    }

    /// Attaches typed per-session user data (accessible from both [`Session`] and [`HostCtx`]).
    pub fn set_user_data<T: 'static>(&mut self, val: T) {
        store_set_user_data(self.vm.session_id, val);
    }

    /// Reads typed per-session user data.
    pub fn with_user_data<T: 'static, R>(&self, f: impl FnOnce(&T) -> R) -> Option<R> {
        let cell = store_get_cell::<T>(self.vm.session_id)?;
        let borrow = cell.borrow();
        borrow.downcast_ref::<T>().map(f)
    }

    /// Mutates typed per-session user data.
    pub fn with_user_data_mut<T: 'static, R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let cell = store_get_cell::<T>(self.vm.session_id)?;
        let mut borrow = cell.borrow_mut();
        borrow.downcast_mut::<T>().map(f)
    }

    /// Clones typed per-session user data (ideal for `Rc<T>` state handles).
    pub fn get_user_data<T: Clone + 'static>(&self) -> Option<T> {
        self.with_user_data(Clone::clone)
    }
}

/// A persistent live VM instance initialized from a program, ready for repeated low-latency calls.
/// Thread-affine (`!Send`) so per-session local host callbacks and user data are cleanly owned.
pub struct Session {
    vm: Vm,
    code: Arc<str>,
    exports: Value,
    cached_func: Arc<crate::bytecode::FuncProto>,
    _local: PhantomData<*const ()>,
}

impl Drop for Session {
    fn drop(&mut self) {
        drop_session_store(self.vm.session_id);
    }
}

impl Session {
    pub(crate) fn start(
        rt: &Runtime,
        code: Code<'_>,
        options: &ProgramOptions,
    ) -> Result<Self, Box<Outcome>> {
        let mut running = run::start(rt, code, options)?;
        let session_id = alloc_session_store();
        running.vm.session_id = session_id;
        let probe = 0u8;
        running.vm.stack_base = &probe as *const u8 as usize;
        running.vm.stack_budget = run::RUN_STACK_BUDGET;
        running.vm.start = crate::time::Instant::now();
        running.vm.slice_restart();
        run::call_main(&mut running.vm);
        let _ = running.vm.drive();
        if running.vm.fatal.is_some() || matches!(running.vm.outcome, Some(Err(_))) {
            drop_session_store(session_id);
            return Err(Box::new(run::finish(*running)));
        }
        let exports = match running.vm.outcome.take() {
            Some(Ok(v)) => v,
            _ => Value::Undef,
        };
        // Pin exports so GC keeps the returned module object and its closures alive.
        running.vm.pinned.push(exports);
        let cached_func = running.vm.native_proto.clone();
        Ok(Session {
            vm: running.vm,
            code: running.code,
            exports,
            cached_func,
            _local: PhantomData,
        })
    }

    /// The value returned by the top-level program (e.g. an object of exported functions).
    #[inline(always)]
    pub fn exports(&self) -> Val {
        Val(self.exports)
    }

    /// Looks up a named function on [`Session::exports`] (or global scope) and pins it for [`Session::call_fn`].
    pub fn export_fn(&mut self, name: &str) -> Option<FnHandle> {
        let key = self.key(name);
        let exports = Val(self.exports);
        if let Some(v) = self.ctx().obj_get(exports, key)
            && let Some(h) = self.ctx().pin_fn(v)
        {
            return Some(h);
        }
        self.global_fn(name)
    }

    /// Borrows the VM context for building/reading values and interning keys.
    #[inline(always)]
    pub fn ctx(&mut self) -> HostCtx<'_> {
        HostCtx { vm: &mut self.vm }
    }

    /// Pre-interns a property name for zero-allocation reads and writes.
    #[inline]
    pub fn key(&mut self, name: &str) -> Key {
        self.ctx().key(name)
    }

    /// Looks up a global variable by name.
    pub fn global(&mut self, name: &str) -> Option<Val> {
        self.ctx().get_global(name)
    }

    /// Looks up a global variable by pre-interned [`Key`].
    #[inline]
    pub fn global_by_key(&self, key: Key) -> Option<Val> {
        if let Some(v) = self.vm.global_map.get(&key.0).copied() {
            return Some(Val(v));
        }
        self.vm
            .global_names
            .iter()
            .position(|&a| a == key.0)
            .and_then(|i| self.vm.globals.get(i).copied())
            .map(Val)
    }

    /// Sets or updates a global variable in this live VM.
    pub fn set_global(&mut self, name: &str, v: Val) {
        self.ctx().set_global(name, v);
    }

    /// Looks up a global function by name and pins it for repeated invocation via [`Session::call_fn`].
    pub fn global_fn(&mut self, name: &str) -> Option<FnHandle> {
        let v = self.global(name)?;
        self.ctx().pin_fn(v)
    }

    /// Arms a recoverable per-entry slice budget of `ms` milliseconds (on `Limits::clock`, e.g. `ThreadCpu`).
    /// Call [`Session::disarm_slice`] when the entry finishes so idle time is not charged.
    pub fn arm_slice(&mut self, ms: u64) {
        self.vm.fatal = None;
        self.vm.limits.slice_ms = Some(ms);
        if self.vm.cpu.is_none() && self.vm.limits.clock == crate::Clock::ThreadCpu {
            self.vm.start_cpu_meter();
        }
        if let Some(c) = self.vm.cpu.as_deref_mut() {
            c.enter();
        }
        self.vm.slice_restart();
        self.vm.rebudget();
    }

    /// Ends the current entry's CPU-time stretch so idle time between entries is not charged.
    pub fn disarm_slice(&mut self) {
        if let Some(c) = self.vm.cpu.as_deref_mut() {
            c.leave(false);
        }
    }

    /// Invokes a pinned guest function synchronously with zero heap allocations on the hot path.
    #[inline]
    pub fn call_fn(&mut self, f: FnHandle, args: &[Val]) -> Result<Val, Diagnostic> {
        self.call_fn_with_this(f, Val::UNDEFINED, args)
    }

    /// Invokes a pinned guest function synchronously with an explicit `this` receiver.
    #[inline]
    pub fn call_fn_with_this(
        &mut self,
        f: FnHandle,
        this: Val,
        args: &[Val],
    ) -> Result<Val, Diagnostic> {
        let func = self
            .vm
            .pinned
            .get(f.0 as usize)
            .copied()
            .unwrap_or(Value::Undef);
        self.call_val(Val(func), this, args)
    }

    /// Invokes a callable JS value directly with an explicit `this` receiver.
    #[inline]
    pub fn call_val(&mut self, f: Val, this: Val, args: &[Val]) -> Result<Val, Diagnostic> {
        match self
            .vm
            .call_direct(&f.0, this.0, args, &mut self.cached_func)
        {
            Ok(slot) => {
                if self.vm.fatal.is_some() {
                    Err(self.format_error(Value::Undef))
                } else {
                    Ok(Val(slot.get()))
                }
            }
            Err(err) => Err(self.format_error(err.get())),
        }
    }

    /// Compiles and executes `source` as a sub-module inside this live session.
    pub fn eval_module(&mut self, source: &str, name: &str) -> Result<Val, Diagnostic> {
        match self.vm.eval_module_code(source, name) {
            Ok(v) => {
                if self.vm.fatal.is_some() {
                    Err(self.format_error(Value::Undef))
                } else {
                    Ok(Val(v))
                }
            }
            Err(err) => Err(self.format_error(err)),
        }
    }

    /// Runs all queued Promise / microtask jobs in this session without failing on externally pending Promises.
    pub fn drain_jobs(&mut self) -> Result<(), Diagnostic> {
        let probe = 0u8;
        self.vm.stack_base = &probe as *const u8 as usize;
        self.vm.stack_budget = run::RUN_STACK_BUDGET;
        while let Some(job) = self.vm.jobs.pop_front() {
            if let Err(err) = self.vm.tick() {
                return Err(self.format_error(err));
            }
            if let Err(err) = self.vm.run_job(job) {
                return Err(self.format_error(err));
            }
            if self.vm.fatal.is_some() {
                return Err(self.format_error(Value::Undef));
            }
        }
        Ok(())
    }

    /// Whether any Promise / microtask jobs are waiting to run.
    #[inline(always)]
    pub fn has_pending_jobs(&self) -> bool {
        !self.vm.jobs.is_empty()
    }

    /// Reachable heap bytes held by this session's VM.
    pub fn memory_bytes(&self) -> usize {
        crate::heap::measure(&self.vm) as usize
    }

    /// Runs one bounded incremental GC step between UI frames.
    pub fn gc_step(&mut self) {
        self.vm.gc_step_once();
    }

    /// Runs a full garbage collection cycle and releases empty trailing heap chunks back to the OS.
    pub fn collect_garbage(&mut self) {
        self.vm.gc_collect_full();
    }

    /// The limits configured on this session.
    pub fn limits(&self) -> &Limits {
        &self.vm.limits
    }

    /// Pins a callable value.
    pub fn pin_fn(&mut self, v: Val) -> Option<FnHandle> {
        self.ctx().pin_fn(v)
    }

    /// Reads a pinned function value.
    #[inline(always)]
    pub fn get_fn(&self, handle: FnHandle) -> Val {
        Val(self
            .vm
            .pinned
            .get(handle.0 as usize)
            .copied()
            .unwrap_or(Value::Undef))
    }

    /// Releases a pinned function handle.
    pub fn unpin_fn(&mut self, handle: FnHandle) {
        self.ctx().unpin_fn(handle);
    }

    /// Pins an arbitrary JS value.
    pub fn pin_val(&mut self, v: Val) -> ValHandle {
        self.ctx().pin_val(v)
    }

    /// Reads a pinned JS value.
    #[inline(always)]
    pub fn get_val(&self, handle: ValHandle) -> Val {
        Val(self
            .vm
            .pinned
            .get(handle.0 as usize)
            .copied()
            .unwrap_or(Value::Undef))
    }

    /// Releases a pinned value handle.
    pub fn unpin_val(&mut self, handle: ValHandle) {
        self.ctx().unpin_val(handle);
    }

    /// Releases a raw pinned slot index (from FnHandle::raw or ValHandle::raw).
    pub fn unpin_slot(&mut self, raw: u32) {
        self.ctx().free_pin(raw);
    }

    /// Attaches typed per-session user data.
    pub fn set_user_data<T: 'static>(&mut self, val: T) {
        store_set_user_data(self.vm.session_id, val);
    }

    /// Reads typed per-session user data.
    pub fn with_user_data<T: 'static, R>(&self, f: impl FnOnce(&T) -> R) -> Option<R> {
        let cell = store_get_cell::<T>(self.vm.session_id)?;
        let borrow = cell.borrow();
        borrow.downcast_ref::<T>().map(f)
    }

    /// Mutates typed per-session user data.
    pub fn with_user_data_mut<T: 'static, R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let cell = store_get_cell::<T>(self.vm.session_id)?;
        let mut borrow = cell.borrow_mut();
        borrow.downcast_mut::<T>().map(f)
    }

    /// Clones typed per-session user data.
    pub fn get_user_data<T: Clone + 'static>(&self) -> Option<T> {
        self.with_user_data(Clone::clone)
    }

    #[cold]
    #[inline(never)]
    fn format_error(&mut self, err: Value) -> Diagnostic {
        if let Some((kind, msg)) = self.vm.fatal.take() {
            return Diagnostic {
                kind,
                message: msg.into(),
                location: None,
                suggestions: Vec::new(),
            };
        }
        let message = self
            .vm
            .string_of(&err)
            .map(|s| crate::strings::host_text(self.vm.text(s)).into_owned())
            .unwrap_or_else(|_| "Uncaught exception".to_owned());
        let location = if let Value::Obj(id) = err
            && let Kind::Error(Some(f)) = &self.vm.heap[id as usize].kind
        {
            f.offset.map(|o| run::line_col(&self.code, o))
        } else {
            None
        };
        Diagnostic {
            kind: DiagnosticKind::ExecutionFailure,
            message: message.into(),
            location,
            suggestions: Vec::new(),
        }
    }
}
