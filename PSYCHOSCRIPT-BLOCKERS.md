# PsychoScript Upstream Extensions & Runtime Blockers

This document tracks every surgical extension added to `vendor/psychoscript` (forked from `anomalyco/psychoscript` PR #139 `perf/beat-luau` `74c03929`) so `opencode-rune` can run plugins on pure-Rust PsychoScript without `mlua` or `rune-luau`, along with remaining upstream runtime limitations.

All changes in `vendor/psychoscript` preserve `#![deny(unsafe_code)]` and keep `Vm: Send` intact.

---

## 1. Vendored Extensions to Upstream (`vendor/psychoscript`)

### 1.1 Standalone Package Manifest
- **Files:** `vendor/psychoscript/Cargo.toml`, `vendor/psychoscript/src/lib.rs` (added `#![allow(clippy::disallowed_methods)]` so workspace clippy rules on `std::env::var` / `SystemTime::now` do not reject PsychoScript's built-in `Date` / RNG seeding, which already uses `web-time` on `wasm32` in `src/time.rs`)
- **Change:** Replaced workspace-inherited fields (`edition.workspace`, `license.workspace`, `repository.workspace`, `rust-version.workspace`, `readme = "../../README.md"`) with standalone values and removed `[dev-dependencies]` self-reference so `vendor/psychoscript` builds cleanly inside another Cargo workspace.

### 1.2 Source Size Cap Raised for Multi-Feature Plugins
- **File:** `vendor/psychoscript/src/compiler.rs`
- **Change:** Raised `MAX_SOURCE_BYTES` from `256 * 1024` (256 KiB) to `1024 * 1024` (1 MiB) so large plugin modules (e.g., `browser/init.js`) do not fail compilation on source length.

### 1.3 `Val` Type Predicates & Safe Integer Extraction
- **File:** `vendor/psychoscript/src/session.rs`
- **Change:** Added `Val::is_bool`, `Val::is_num`, `Val::is_str`, `Val::is_obj_ref`, `Val::as_i64` (exact IEEE 754 safe integer check), plus `From<i64>` and `From<usize>`. Added `Key::raw`, `FnHandle::raw`, and `ValHandle::raw`.

### 1.4 `DirectArgs::this()` Receiver Forwarding
- **Files:** `vendor/psychoscript/src/session.rs`, `vendor/psychoscript/src/vm.rs`, `vendor/psychoscript/src/host.rs`
- **Change:** Forwarded the call receiver (`this`) in both the fast `argc <= 8` `Body::Direct` dispatch path (`vm.rs`) and `host_native` (`host.rs`) via `DirectArgs::with_this`, exposing `DirectArgs::this(&self) -> Val` so direct host functions can implement JS methods.

### 1.5 `HostCtx` Heap Inspection, Bytes, Dynamic Functions, Re-Entrant Calls & Pinning
- **Files:** `vendor/psychoscript/src/session.rs`, `vendor/psychoscript/src/host.rs`, `vendor/psychoscript/src/vm.rs`, `vendor/psychoscript/src/lib.rs`
- **Changes:**
  - **Type predicates & metadata:** `is_array`, `is_object`, `is_plain_object`, `is_fn`, `is_bytes`, `type_name`, `obj_id`, `obj_is_frozen`, `key_name`, `to_string_lossy`, `format_val`, `error`.
  - **Own-property iteration:** `obj_for_each(&self, obj, f)` and `obj_for_each_key(&self, obj, f)` (own enumerable data properties in insertion order, zero allocations; powers `Data::from_val` and pre-interned `Key -> Atom` UI prop decoding).
  - **Binary buffers:** `as_bytes(&self, v) -> Option<&[u8]>` (borrows `Uint8Array`, `Buffer`, `ArrayBuffer`, or any typed array) and `new_bytes(&mut self, bytes: &[u8]) -> Val` (allocates a `Uint8Array`).
  - **On-the-fly host functions:** `new_direct_fn(&mut self, f: HostFunction) -> Val` (via `host::wrap_direct`) and thread-affine `new_local_fn(&mut self, name, f)` (allowing `!Send` UI-thread closures capturing `Rc<...>` / `RefCell<...>` without breaking `Vm: Send`).
  - **Re-entrant JS calls:** `call_fn_val(&mut self, f, this, args) -> Result<Val, Val>` and guarded `self.stack_base` update in `Vm::call_direct` (`if self.native_depth == 0`) so synchronous `Rust -> JS -> Rust -> JS` calls (`view.Memo`, `ui.each`, `ui.virtualList`, `require`) preserve stack overflow protection.
  - **GC-rooted arbitrary values & pin slot recycling:** Exported `ValHandle` with `pin_val`, `get_val`, `unpin_val`, `get_fn`, and `Session::unpin_slot`, backed by `Vm::pinned_free: Vec<u32>` so long-lived UI sessions pinning/unpinning callbacks across renders never leak slots in `Vm::pinned`.
  - **Globals & dynamic sub-modules:** `set_global`, `get_global`, `get_global_by_key`, and `eval_module(source, name)` (implemented by `Vm::eval_module_code`, which compiles and appends new `protos`, `consts`, `templates`, and `globals` with rebased opcode indices into the live VM, clears `is_async` / `is_program` on the module entry `FuncProto` so synchronous `Op::Return` returns the module value directly instead of routing through async `program_result` crossing, and refreshes `stack_base` when `native_depth == 0` — enabling sandboxed multi-file `require("./foo")` / `require("@self/foo")`).

### 1.6 `Session` Lifecycle, Native Promise Draining, Recoverable Watchdog Slices & User Data
- **Files:** `vendor/psychoscript/src/session.rs`, `vendor/psychoscript/src/vm.rs`, `vendor/psychoscript/src/collector.rs`
- **Changes:**
  - **Async Promise microtask draining:** `Session::drain_jobs() -> Result<(), Diagnostic>` and `Session::has_pending_jobs() -> bool` (exposed `Vm::tick` as `pub(crate)`) so settling externally pinned `resolve`/`reject` `FnHandle`s from background `Completer`s drives native `async`/`await` + `Promise` chains without failing on still-pending external Promises.
  - **Recoverable per-entry slice watchdog:** `Session::arm_slice(ms)` / `Session::disarm_slice()` (exposed `Vm::rebudget` as `pub(crate)`) arms `Limits::slice_ms` on `Clock::ThreadCpu`, resets stale `vm.fatal`, and cleanly pauses the CPU meter between entries so one runaway handler unwinds safely without permanently killing the VM.
  - **Memory reporting & incremental GC:** `Session::memory_bytes() -> usize` (via `crate::heap::measure`) and `Session::gc_step()` (via `Vm::gc_step_once`) for incremental sweeping between UI frames and full `Session::collect_garbage()` on rest.
  - **Per-session typed user data:** `set_user_data`, `with_user_data`, `with_user_data_mut`, and `get_user_data` on both `Session` and `HostCtx`, stored in a thread-local store keyed by `Vm::session_id` and cleaned up safely via `SESSION_STORES.try_with(...)` in `Drop for Session` so dropping a `Session` from another `thread_local!` destructor during thread teardown never panics with `AccessError` (`Session` is `!Send + !Sync` via `PhantomData<*const ()>`).

---

## 2. Remaining Upstream PsychoScript Runtime Limitations

Plugin authors and host integrators should be aware of the following upstream language/runtime constraints:

1. **No ES module `import` / `export` syntax:** PsychoScript compiles scripts in script mode (not ESM). Plugins use sandboxed CommonJS `require("...")` with either `return exportsObj;` or `module.exports = ...;`.
2. **No `Proxy` or `Reflect`:** JS `Proxy` objects are unsupported; host handles and reactive state must use plain objects, getters/setters, or explicit methods.
3. **No circular references across host/JSON boundaries:** Cyclic JS object graphs cannot cross `Data` or `JSON.stringify` (`Data::from_val` stops at `MAX_DEPTH = 64` and `MAX_VALUES = 65_536`).
4. **`WeakMap` / `WeakSet` strong tracing:** Upstream PsychoScript's GC traces `WeakMap` and `WeakSet` entries strongly rather than ephemerally, so long-lived plugins should avoid storing short-lived per-render objects in a long-lived `WeakMap` (note: `rune-psychoscript`'s `Signal` / `Connection` implementation in `prelude.js` uses closures instead of `WeakMap` specifically to avoid leaks).
5. **`regress` RegExp backtracking (ReDoS):** PsychoScript uses `regress` for JS regular expressions without an internal regex step counter; catastrophic backtracking inside a single regex match is not interrupted until the regex call returns. Avoid untrusted or pathological regexes in hot plugin paths.
6. **Dynamic `eval_module` source locations:** Because `Vm::code` stores only the initial session source, sub-modules loaded via `eval_module` clear per-instruction source offsets (`p.pos` / `p.sites` / `p.text`) to prevent cross-file offset mismatches; syntax errors still report exact `file:line:col` at compile time.
7. **Thread-affine `Session`:** `Session` is `!Send + !Sync` to safely support UI-thread `Rc` callbacks and user data. Off-thread work must use `rune_psychoscript::spawn_blocking` + `Completer` with `Send` `Data` payloads.
8. **Single-borrow `&mut Session` vs. re-entrant host callbacks:** Unlike `mlua` (whose C Lua state permits arbitrary `Rust -> Lua -> Rust -> Lua` re-entrancy through shared `&Lua`), PsychoScript executes bytecode through `&mut Session` inside `RefCell<Session>`. Nested JS calls *through the active `HostCtx`* (`ctx.call_fn_val`) work cleanly (powering `view.Memo`, `ui.each`, `ui.virtualList`, `require`), whereas a host service method must not synchronously re-enter the *same* plugin's `Script::eval_fn` via `RefCell::borrow_mut` (e.g., `Commands.Keybind` and `Commands.Run` read static command specs directly, and `Script::is_entered()` / `Inner::try_timed` guard against same-VM re-entry without panicking).
9. **JS `null`/`undefined` own properties in UI props objects:** Unlike Luau tables (where `{ fill = nil }` omits the key), JS object literals like `{ fill: active ? "accent" : null }` materialize own properties with `null`/`undefined` values. `rune-psychoscript`'s `Props::decode_val`, `decode_props`, and `collect_host_props` all treat `Val::is_nullish()` as omitted.
