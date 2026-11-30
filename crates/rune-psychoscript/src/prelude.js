// Runs once in every VM before user code executes.
// Installs global `task`, `console`, and returns helpers for signals, async Promises, and @opencode/plugin.
return (function(host) {
  function reportTaskError(err) {
    let msg;
    if (err && typeof err === "object" && typeof err.message === "string") {
      msg = err.name ? (err.name + ": " + err.message) : err.message;
    } else {
      msg = String(err);
    }
    host.reportError(msg);
  }

  function runCatching(fn, args) {
    try {
      const res = fn(...args);
      if (res && typeof res === "object" && typeof res.then === "function") {
        res.then(undefined, reportTaskError);
      }
      return res;
    } catch (err) {
      reportTaskError(err);
      return undefined;
    }
  }

  const task = {
    spawn(fn, ...args) {
      if (typeof fn !== "function") {
        throw new TypeError("task.spawn needs a function");
      }
      let cancelled = false;
      runCatching(fn, args);
      return {
        __id: 0,
        cancel() { cancelled = true; },
        get cancelled() { return cancelled; },
      };
    },
    defer(fn, ...args) {
      if (typeof fn !== "function") {
        throw new TypeError("task.defer needs a function");
      }
      const id = host.defer(function() { runCatching(fn, args); });
      return {
        __id: id,
        cancel() { host.cancel(id); },
      };
    },
    delay(seconds, fn, ...args) {
      if (typeof fn !== "function") {
        throw new TypeError("task.delay needs a function");
      }
      const s = typeof seconds === "number" && seconds > 0 ? seconds : 0;
      const id = host.delay(s, function() { runCatching(fn, args); });
      return {
        __id: id,
        cancel() { host.cancel(id); },
      };
    },
    wait(seconds) {
      const s = typeof seconds === "number" && seconds > 0 ? seconds : 0;
      return new Promise(function(resolve) {
        host.wait(s, resolve);
      });
    },
    cancel(handle) {
      if (handle && typeof handle === "object") {
        if (typeof handle.cancel === "function") {
          handle.cancel();
        } else if (typeof handle.__id === "number" && handle.__id > 0) {
          host.cancel(handle.__id);
        }
      } else if (typeof handle === "number" && handle > 0) {
        host.cancel(handle);
      }
    },
  };

  function makeSignal(withFire) {
    let list = [];
    let waiting = [];
    let version = 0;

    function addConn(fn, once) {
      if (typeof fn !== "function") {
        throw new TypeError("Connect and Once need a function");
      }
      let connected = true;
      const entry = { fn, once, isConnected: () => connected, disconnect: null };
      const conn = {
        get Connected() { return connected; },
        Disconnect() {
          if (!connected) return;
          connected = false;
          const i = list.indexOf(entry);
          if (i >= 0) list.splice(i, 1);
        },
      };
      entry.disconnect = conn.Disconnect;
      list.push(entry);
      return conn;
    }

    function fire(...args) {
      version += 1;
      if (list.length > 0) {
        const snap = list.slice();
        for (let i = 0; i < snap.length; i++) {
          const e = snap[i];
          if (e.isConnected()) {
            if (e.once) e.disconnect();
            task.spawn(e.fn, ...args);
          }
        }
      }
      if (waiting.length > 0) {
        const w = waiting;
        waiting = [];
        for (let i = 0; i < w.length; i++) {
          w[i](args.length <= 1 ? args[0] : args);
        }
      }
    }

    const sig = {
      Connect(fn) { return addConn(fn, false); },
      Once(fn) { return addConn(fn, true); },
      Wait() {
        return new Promise(function(resolve) {
          waiting.push(resolve);
        });
      },
    };
    if (withFire) {
      sig.Fire = fire;
      sig.Version = function() { return version; };
    }
    return { signal: sig, fire };
  }

  function makeAsync(submit, name) {
    return function(...args) {
      return new Promise(function(resolve, reject) {
        try {
          submit(resolve, reject, args);
        } catch (err) {
          reject(err);
        }
      });
    };
  }

  function makeDefine(half) {
    return function(setup) {
      if (typeof setup !== "function") {
        throw new TypeError("plugin.define" + (half === "window" ? "Window" : "App") + " needs a setup function");
      }
      return {
        __half: half,
        __setup: setup,
      };
    };
  }

  const consoleObj = {
    log(...args) { host.log(0, args); },
    info(...args) { host.log(0, args); },
    warn(...args) { host.log(1, args); },
    error(...args) { host.log(2, args); },
  };

  return {
    task,
    console: consoleObj,
    signal() { return makeSignal(false); },
    scriptSignal() { return makeSignal(true).signal; },
    asyncFn: makeAsync,
    runTask(fn, args) { return runCatching(fn, args || []); },
    pluginModule: {
      defineWindow: makeDefine("window"),
      defineApp: makeDefine("app"),
    },
  };
});
