//! Official-DSH-aligned TypeScript Programmatic Tool Calling (`run_code`) runtime.
//!
//! Aligns model-facing `run_code` syntax, `await tools.<name>(args)`, `Promise.all([...])`,
//! `inspect(...values)`, and `ToolCallError` with DeepSeek Harness 0.4.0's TypeScript PTC.
//!
//! Execution backends:
//! - **`--features embedded-v8`** (recommended for static musl RL binaries): executes
//!   type-stripped TypeScript directly inside a persistent in-process Google V8 isolate
//!   (`v8` + `oxc` TypeScript stripping), with true concurrent `Promise.all` host tool calls,
//!   deadline pause while host tools run, and hard CPU termination via `IsolateHandle::terminate_execution()`.
//! - **Default build (without `embedded-v8`)**: runs the identical TypeScript protocol via a
//!   persistent local `node` (`>= 22.18` or `--experimental-strip-types`) worker subprocess.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use rl_core::{PromptSection, RegistryHandle, Tool, ToolContext};
use rl_protocol::{ToolCall, ToolDefinition, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Mutex;

use super::ptc::PtcConfig;

/// Language runtime used by `run_code` in PTC mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PtcLang {
    /// Official DSH-aligned TypeScript (`await tools.<name>(args)`, `inspect(...)`, V8 / Node).
    #[default]
    Ts,
    /// Legacy Python 3 REPL (`tools.<name>(...)`, `print(...)`).
    Python,
}

impl PtcLang {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ts" | "typescript" | "js" | "node" | "v8" => Ok(Self::Ts),
            "py" | "python" | "python3" => Ok(Self::Python),
            other => bail!("unknown --ptc-lang {:?}; expected `ts` or `python`", other),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ts => "ts",
            Self::Python => "python",
        }
    }
}

/// Shared JS bootstrap installed inside each persistent V8/Node TypeScript PTC context.
const TS_BOOTSTRAP_JS: &str = r#"
(function () {
  const MAX_OUT_CHARS = 524288;
  const TOOL_RESULT_TAG = Symbol.for("dsh.ptc.toolResult");

  class ToolCallError extends Error {
    constructor(toolName, message) {
      super(message);
      this.name = "ToolCallError";
      this.toolName = String(toolName || "tool");
    }
  }
  globalThis.ToolCallError = ToolCallError;

  const resolvers = new Map();
  let primaryArgs = {};
  try {
    primaryArgs = JSON.parse(globalThis.__dsh_primary_args_json || "{}");
  } catch (_) {}

  function formatVal(v, depth = 0) {
    if (v === null) return "null";
    if (v === undefined) return "undefined";
    if (typeof v === "string") return v;
    if (typeof v === "number" || typeof v === "boolean" || typeof v === "bigint") return String(v);
    if (typeof v === "function") return `[Function: ${v.name || "anonymous"}]`;
    if (v instanceof Error) return v.stack || `${v.name}: ${v.message}`;
    if (v && typeof v === "object" && v[TOOL_RESULT_TAG] === true) {
      return typeof v.content === "string" ? v.content : String(v.content ?? "");
    }
    if (depth > 4) return "[Object]";
    try {
      return JSON.stringify(v, null, 2);
    } catch (_) {
      return String(v);
    }
  }

  function emitLine(args) {
    const parts = [];
    for (let i = 0; i < args.length; i++) {
      parts.push(formatVal(args[i]));
    }
    globalThis.__dsh_emit_output(parts.join(" ") + "\n");
  }

  globalThis.inspect = function inspect(...values) {
    emitLine(values);
  };
  globalThis.console = {
    log: (...values) => emitLine(values),
    info: (...values) => emitLine(values),
    warn: (...values) => emitLine(["[warn]", ...values]),
    error: (...values) => emitLine(["[error]", ...values]),
  };
  globalThis.require = function require(spec) {
    throw new Error(
      `Module loading (require(${JSON.stringify(spec)})) is disabled in TypeScript PTC; use \`await tools.<name>(args)\` instead.`
    );
  };

  function normalizeArgs(toolName, rawArgs) {
    if (rawArgs === undefined || rawArgs === null) return {};
    if (typeof rawArgs === "string" && Object.prototype.hasOwnProperty.call(primaryArgs, toolName)) {
      return { [primaryArgs[toolName]]: rawArgs };
    }
    if (typeof rawArgs !== "object" || Array.isArray(rawArgs)) {
      throw new TypeError(`tools.${toolName}(args) expects an arguments object (e.g. {})`);
    }
    return rawArgs;
  }

  globalThis.tools = new Proxy(
    {},
    {
      get(_target, prop) {
        if (typeof prop === "symbol") return undefined;
        const toolName = String(prop);
        return function callHostTool(rawArgs) {
          let normalized;
          try {
            normalized = normalizeArgs(toolName, rawArgs);
          } catch (err) {
            return Promise.reject(err);
          }
          let payload;
          try {
            payload = JSON.stringify(normalized);
          } catch (err) {
            return Promise.reject(new TypeError(`tool arguments must be lossless JSON: ${err.message}`));
          }
          return new Promise((resolve, reject) => {
            const id = globalThis.__dsh_enqueue_tool(toolName, payload);
            resolvers.set(id, { resolve, reject, toolName });
          });
        };
      },
    }
  );

  globalThis.__dsh_settle_tool = function __dsh_settle_tool(id, isError, content, metaJson) {
    const entry = resolvers.get(id);
    if (!entry) return;
    resolvers.delete(id);
    if (isError) {
      entry.reject(new ToolCallError(entry.toolName, content || "tool failed"));
      return;
    }
    let meta = null;
    if (metaJson && metaJson !== "null") {
      try {
        meta = JSON.parse(metaJson);
      } catch (_) {}
    }
    const obj = {
      content: String(content ?? ""),
      is_error: false,
      metadata: meta,
      [TOOL_RESULT_TAG]: true,
      toString() {
        return this.content;
      },
      valueOf() {
        return this.content;
      },
    };
    if (meta && typeof meta === "object" && !Array.isArray(meta)) {
      for (const [k, v] of Object.entries(meta)) {
        if (!(k in obj)) obj[k] = v;
      }
    }
    entry.resolve(obj);
  };

  globalThis.__dsh_exec_state = { done: true, ok: true, returnText: "", errorText: "" };

  globalThis.__dsh_start_exec = function __dsh_start_exec(fn) {
    globalThis.__dsh_exec_state = { done: false, ok: true, returnText: "", errorText: "" };
    Promise.resolve()
      .then(() => fn())
      .then(
        (val) => {
          const returnText = val === undefined ? "" : formatVal(val);
          globalThis.__dsh_exec_state = { done: true, ok: true, returnText, errorText: "" };
        },
        (err) => {
          const errorText = err instanceof Error ? err.stack || `${err.name}: ${err.message}` : String(err);
          globalThis.__dsh_exec_state = { done: true, ok: false, returnText: "", errorText };
        }
      );
  };
})();
"#;

/// Derive a map of `tool_name -> primary_string_arg` from registered tool schemas so
/// single-string shorthand calls like `tools.bash("git status")` work cleanly.
fn build_primary_args_map(registry: &rl_core::PluginRegistry) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for def in registry.all_tool_definitions() {
        if def.name == "run_code" {
            continue;
        }
        let Some(props) = def.parameters.get("properties").and_then(|v| v.as_object()) else {
            continue;
        };
        let required: Vec<&str> = def
            .parameters
            .get("required")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();
        if let Some(first_req) = required.first()
            && props
                .get(*first_req)
                .and_then(|p| p.get("type"))
                .and_then(|t| t.as_str())
                == Some("string")
        {
            map.insert(def.name.clone(), (*first_req).to_string());
            continue;
        }
        for preferred in ["command", "file_path", "path", "pattern", "input", "name", "id"] {
            if props
                .get(preferred)
                .and_then(|p| p.get("type"))
                .and_then(|t| t.as_str())
                == Some("string")
            {
                map.insert(def.name.clone(), preferred.to_string());
                break;
            }
        }
    }
    map
}

async fn execute_host_tool_batch(
    registry: &Arc<rl_core::PluginRegistry>,
    ctx: &ToolContext,
    batch: Vec<(u64, String, String)>,
) -> Vec<(u64, bool, String, String)> {
    let mut join_set = tokio::task::JoinSet::new();
    for (idx, (id, name, args_json)) in batch.into_iter().enumerate() {
        let reg = registry.clone();
        let ctx_clone = ctx.clone();
        join_set.spawn(async move {
            if name == "run_code" {
                return (
                    idx,
                    id,
                    true,
                    "recursive `run_code` calls are forbidden".to_string(),
                    "null".to_string(),
                );
            }
            let args: Value = match serde_json::from_str(&args_json) {
                Ok(v) => v,
                Err(err) => {
                    return (
                        idx,
                        id,
                        true,
                        format!("invalid JSON tool arguments: {err}"),
                        "null".to_string(),
                    );
                }
            };
            let Some(tool) = reg.get_tool(&name) else {
                return (
                    idx,
                    id,
                    true,
                    format!("unknown tool `{name}`"),
                    "null".to_string(),
                );
            };
            let mut tc = ToolCall {
                id: format!("ptc-ts-{}", uuid::Uuid::new_v4()),
                name: name.clone(),
                arguments: args,
            };
            match reg.run_pre_tool_hooks(&ctx_clone, &mut tc).await {
                Ok(Some(denied)) => {
                    return (
                        idx,
                        id,
                        true,
                        denied.content,
                        denied
                            .metadata
                            .map(|m| m.to_string())
                            .unwrap_or_else(|| "null".to_string()),
                    );
                }
                Ok(None) => {}
                Err(err) => {
                    return (
                        idx,
                        id,
                        true,
                        format!("pre-tool hook error: {err}"),
                        "null".to_string(),
                    );
                }
            }
            let mut res = match tool.execute(&ctx_clone, tc.arguments.clone()).await {
                Ok(r) => r,
                Err(err) => ToolResult {
                    call_id: tc.id.clone(),
                    name: name.clone(),
                    content: format!("tool `{name}` error: {err}"),
                    is_error: true,
                    metadata: None,
                },
            };
            res.call_id = tc.id.clone();
            res.name = name.clone();
            let meta_json = res
                .metadata
                .map(|m| m.to_string())
                .unwrap_or_else(|| "null".to_string());
            (idx, id, res.is_error, res.content, meta_json)
        });
    }

    let mut ordered = Vec::new();
    while let Some(joined) = join_set.join_next().await {
        match joined {
            Ok(item) => ordered.push(item),
            Err(err) => ordered.push((
                usize::MAX,
                0,
                true,
                format!("internal PTC batch join error: {err}"),
                "null".to_string(),
            )),
        }
    }
    ordered.sort_by_key(|item| item.0);
    ordered
        .into_iter()
        .map(|(_, id, is_err, content, meta)| (id, is_err, content, meta))
        .collect()
}

// ============================================================================
// Embedded Google V8 Engine (`--features embedded-v8`)
// ============================================================================

#[cfg(feature = "embedded-v8")]
mod v8_engine {
    use super::*;
    use oxc_allocator::Allocator;
    use oxc_codegen::Codegen;
    use oxc_parser::Parser;
    use oxc_semantic::SemanticBuilder;
    use oxc_span::SourceType;
    use oxc_transformer::{TransformOptions, Transformer};
    use std::sync::Once;
    use std::sync::mpsc as std_mpsc;
    use std::thread::JoinHandle;
    use tokio::sync::mpsc as tokio_mpsc;

    static V8_INIT: Once = Once::new();

    fn init_v8_once() {
        V8_INIT.call_once(|| {
            let platform = v8::new_default_platform(0, false).make_shared();
            v8::V8::initialize_platform(platform);
            v8::V8::initialize();
        });
    }

    /// Strip TypeScript type annotations into runnable ES2025 JS wrapped in an async IIFE factory.
    pub fn strip_ts_program(code: &str) -> Result<String> {
        let wrapped = format!("async function __dsh_ptc_entry__() {{\n{code}\n}}\n__dsh_ptc_entry__;");
        let allocator = Allocator::default();
        let source_type = SourceType::ts();
        let ret = Parser::new(&allocator, &wrapped, source_type).parse();
        if !ret.diagnostics.is_empty() {
            let errs = ret
                .diagnostics
                .iter()
                .take(4)
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("; ");
            bail!("TypeScript syntax error: {errs}");
        }
        let mut program = ret.program;
        let scoping = SemanticBuilder::new().build(&program).semantic.into_scoping();
        let mut opts = TransformOptions::default();
        opts.typescript.only_remove_type_imports = true;
        let tr = Transformer::new(&allocator, Path::new("run_code.ts"), &opts)
            .build_with_scoping(scoping, &mut program);
        if !tr.diagnostics.is_empty() {
            let errs = tr
                .diagnostics
                .iter()
                .take(4)
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("; ");
            bail!("TypeScript transform error: {errs}");
        }
        Ok(Codegen::new().build(&program).code)
    }

    struct V8BridgeState {
        pending_calls: Vec<(u64, String, String)>,
        output: String,
        output_truncated: bool,
        next_call_id: u64,
    }

    impl Default for V8BridgeState {
        fn default() -> Self {
            Self {
                pending_calls: Vec::new(),
                output: String::new(),
                output_truncated: false,
                next_call_id: 1,
            }
        }
    }

    enum HostMsg {
        Exec { js_code: String },
        ToolResults(Vec<(u64, bool, String, String)>),
        Shutdown,
    }

    pub enum WorkerMsg {
        ToolBatch(Vec<(u64, String, String)>),
        Done {
            ok: bool,
            output: String,
            return_text: String,
            error_text: String,
            truncated: bool,
        },
    }

    fn cb_enqueue_tool(
        scope: &mut v8::PinScope<'_, '_>,
        args: v8::FunctionCallbackArguments<'_>,
        mut retval: v8::ReturnValue<'_>,
    ) {
        let name = args.get(0).to_rust_string_lossy(scope);
        let args_json = args.get(1).to_rust_string_lossy(scope);
        let id = if let Some(st) = scope.get_slot_mut::<V8BridgeState>() {
            let id = st.next_call_id;
            st.next_call_id = st.next_call_id.saturating_add(1);
            st.pending_calls.push((id, name, args_json));
            id
        } else {
            0
        };
        retval.set(v8::Number::new(scope, id as f64).into());
    }

    fn cb_emit_output(
        scope: &mut v8::PinScope<'_, '_>,
        args: v8::FunctionCallbackArguments<'_>,
        _retval: v8::ReturnValue<'_>,
    ) {
        const CAP: usize = 524_288;
        let text = args.get(0).to_rust_string_lossy(scope);
        if let Some(st) = scope.get_slot_mut::<V8BridgeState>() {
            if st.output.len() < CAP {
                let rem = CAP - st.output.len();
                if text.len() <= rem {
                    st.output.push_str(&text);
                } else {
                    let mut end = rem;
                    while end > 0 && !text.is_char_boundary(end) {
                        end -= 1;
                    }
                    st.output.push_str(&text[..end]);
                    st.output_truncated = true;
                }
            } else {
                st.output_truncated = true;
            }
        }
    }

    fn run_v8_thread(
        primary_args_json: String,
        host_rx: std_mpsc::Receiver<HostMsg>,
        worker_tx: tokio_mpsc::UnboundedSender<WorkerMsg>,
        handle_tx: std_mpsc::SyncSender<v8::IsolateHandle>,
    ) {
        init_v8_once();
        let isolate = &mut v8::Isolate::new(Default::default());
        isolate.set_slot(V8BridgeState::default());
        let _ = handle_tx.send(isolate.thread_safe_handle());

        v8::scope!(let scope, isolate);
        let context = v8::Context::new(scope, Default::default());
        let scope = &mut v8::ContextScope::new(scope, context);

        // Install native Rust callbacks & primary args map onto globalThis.
        let global = context.global(scope);
        if let (Some(k), Some(v)) = (
            v8::String::new(scope, "__dsh_primary_args_json"),
            v8::String::new(scope, &primary_args_json),
        ) {
            global.set(scope, k.into(), v.into());
        }
        if let (Some(k), Some(f)) = (
            v8::String::new(scope, "__dsh_enqueue_tool"),
            v8::Function::new(scope, cb_enqueue_tool),
        ) {
            global.set(scope, k.into(), f.into());
        }
        if let (Some(k), Some(f)) = (
            v8::String::new(scope, "__dsh_emit_output"),
            v8::Function::new(scope, cb_emit_output),
        ) {
            global.set(scope, k.into(), f.into());
        }

        // Run bootstrap JS.
        if let Some(src) = v8::String::new(scope, TS_BOOTSTRAP_JS)
            && let Some(script) = v8::Script::compile(scope, src, None)
        {
            let _ = script.run(scope);
        }

        while let Ok(msg) = host_rx.recv() {
            match msg {
                HostMsg::Shutdown => break,
                HostMsg::ToolResults(_) => {}
                HostMsg::Exec { js_code } => {
                    if let Some(st) = scope.get_slot_mut::<V8BridgeState>() {
                        st.pending_calls.clear();
                        st.output.clear();
                        st.output_truncated = false;
                    }

                    v8::tc_scope!(let tc, scope);
                    let compiled = v8::String::new(tc, &js_code)
                        .and_then(|s| v8::Script::compile(tc, s, None));
                    let Some(script) = compiled else {
                        let err_msg = tc
                            .exception()
                            .map(|e| e.to_rust_string_lossy(tc))
                            .unwrap_or_else(|| "V8 script compile error".to_string());
                        let _ = worker_tx.send(WorkerMsg::Done {
                            ok: false,
                            output: String::new(),
                            return_text: String::new(),
                            error_text: err_msg,
                            truncated: false,
                        });
                        continue;
                    };

                    let Some(fn_val) = script.run(tc) else {
                        let err_msg = if tc.is_execution_terminating() {
                            "TypeScript execution timed out".to_string()
                        } else {
                            tc.exception()
                                .map(|e| e.to_rust_string_lossy(tc))
                                .unwrap_or_else(|| "V8 execution error".to_string())
                        };
                        let (out, trunc) = take_output(tc);
                        let _ = worker_tx.send(WorkerMsg::Done {
                            ok: false,
                            output: out,
                            return_text: String::new(),
                            error_text: err_msg,
                            truncated: trunc,
                        });
                        if tc.is_execution_terminating() {
                            break;
                        }
                        continue;
                    };

                    // Invoke globalThis.__dsh_start_exec(fn_val)
                    let start_key = v8::String::new(tc, "__dsh_start_exec").unwrap();
                    if let Some(start_val) = global.get(tc, start_key.into())
                        && let Ok(start_fn) = v8::Local::<v8::Function>::try_from(start_val)
                    {
                        let _ = start_fn.call(tc, global.into(), &[fn_val]);
                    }
                    tc.perform_microtask_checkpoint();

                    let mut terminated = false;
                    loop {
                        if tc.is_execution_terminating() {
                            terminated = true;
                            break;
                        }

                        let batch = tc
                            .get_slot_mut::<V8BridgeState>()
                            .map(|st| std::mem::take(&mut st.pending_calls))
                            .unwrap_or_default();

                        if !batch.is_empty() {
                            if worker_tx.send(WorkerMsg::ToolBatch(batch)).is_err() {
                                terminated = true;
                                break;
                            }
                            match host_rx.recv() {
                                Ok(HostMsg::ToolResults(results)) => {
                                    let settle_key =
                                        v8::String::new(tc, "__dsh_settle_tool").unwrap();
                                    if let Some(sv) = global.get(tc, settle_key.into())
                                        && let Ok(settle_fn) =
                                            v8::Local::<v8::Function>::try_from(sv)
                                    {
                                        for (id, is_err, content, meta_json) in results {
                                            let id_v: v8::Local<v8::Value> =
                                                v8::Number::new(tc, id as f64).into();
                                            let err_v: v8::Local<v8::Value> =
                                                v8::Boolean::new(tc, is_err).into();
                                            let content_v: v8::Local<v8::Value> =
                                                v8::String::new(tc, &content)
                                                    .unwrap_or_else(|| {
                                                        v8::String::empty(tc)
                                                    })
                                                    .into();
                                            let meta_v: v8::Local<v8::Value> =
                                                v8::String::new(tc, &meta_json)
                                                    .unwrap_or_else(|| {
                                                        v8::String::new(tc, "null").unwrap()
                                                    })
                                                    .into();
                                            let _ = settle_fn.call(
                                                tc,
                                                global.into(),
                                                &[id_v, err_v, content_v, meta_v],
                                            );
                                        }
                                    }
                                    tc.perform_microtask_checkpoint();
                                    continue;
                                }
                                Ok(HostMsg::Shutdown) | Err(_) => {
                                    terminated = true;
                                    break;
                                }
                                Ok(HostMsg::Exec { .. }) => {
                                    terminated = true;
                                    break;
                                }
                            }
                        }

                        // No pending tool calls -> read globalThis.__dsh_exec_state
                        let (done, ok, ret_txt, err_txt) = read_exec_state(tc, global);
                        if done {
                            let (out, trunc) = take_output(tc);
                            let _ = worker_tx.send(WorkerMsg::Done {
                                ok,
                                output: out,
                                return_text: ret_txt,
                                error_text: err_txt,
                                truncated: trunc,
                            });
                            break;
                        } else {
                            let (out, trunc) = take_output(tc);
                            let _ = worker_tx.send(WorkerMsg::Done {
                                ok: false,
                                output: out,
                                return_text: String::new(),
                                error_text: "TypeScript program ended with an unresolved Promise"
                                    .to_string(),
                                truncated: trunc,
                            });
                            break;
                        }
                    }

                    if terminated {
                        let (out, trunc) = take_output(tc);
                        let _ = worker_tx.send(WorkerMsg::Done {
                            ok: false,
                            output: out,
                            return_text: String::new(),
                            error_text: "TypeScript execution timed out".to_string(),
                            truncated: trunc,
                        });
                        break;
                    }
                }
            }
        }
    }

    fn take_output(scope: &mut v8::PinScope<'_, '_>) -> (String, bool) {
        scope
            .get_slot_mut::<V8BridgeState>()
            .map(|st| (std::mem::take(&mut st.output), st.output_truncated))
            .unwrap_or_default()
    }

    fn read_exec_state(
        scope: &mut v8::PinScope<'_, '_>,
        global: v8::Local<'_, v8::Object>,
    ) -> (bool, bool, String, String) {
        let key = v8::String::new(scope, "__dsh_exec_state").unwrap();
        let Some(val) = global.get(scope, key.into()) else {
            return (true, false, String::new(), "missing __dsh_exec_state".into());
        };
        let Ok(obj) = v8::Local::<v8::Object>::try_from(val) else {
            return (true, false, String::new(), "invalid __dsh_exec_state".into());
        };
        let get_bool = |s: &mut v8::PinScope<'_, '_>, name: &str| -> bool {
            v8::String::new(s, name)
                .and_then(|k| obj.get(s, k.into()))
                .map(|v| v.boolean_value(s))
                .unwrap_or(false)
        };
        let get_str = |s: &mut v8::PinScope<'_, '_>, name: &str| -> String {
            v8::String::new(s, name)
                .and_then(|k| obj.get(s, k.into()))
                .map(|v| v.to_rust_string_lossy(s))
                .unwrap_or_default()
        };
        (
            get_bool(scope, "done"),
            get_bool(scope, "ok"),
            get_str(scope, "returnText"),
            get_str(scope, "errorText"),
        )
    }

    pub struct V8SessionWorker {
        host_tx: std_mpsc::Sender<HostMsg>,
        worker_rx: tokio_mpsc::UnboundedReceiver<WorkerMsg>,
        isolate_handle: v8::IsolateHandle,
        _thread: JoinHandle<()>,
    }

    impl V8SessionWorker {
        pub fn spawn(primary_args_json: String) -> Result<Self> {
            let (host_tx, host_rx) = std_mpsc::channel();
            let (worker_tx, worker_rx) = tokio_mpsc::unbounded_channel();
            let (handle_tx, handle_rx) = std_mpsc::sync_channel(1);
            let thread = std::thread::Builder::new()
                .name("dsh-ptc-v8".to_string())
                .spawn(move || run_v8_thread(primary_args_json, host_rx, worker_tx, handle_tx))
                .context("failed to spawn V8 PTC worker thread")?;
            let isolate_handle = handle_rx
                .recv()
                .context("V8 PTC worker thread failed during isolate initialization")?;
            Ok(Self {
                host_tx,
                worker_rx,
                isolate_handle,
                _thread: thread,
            })
        }

        pub async fn exec(
            &mut self,
            code: &str,
            timeout_ms: u64,
            max_tool_calls: usize,
            registry: &Arc<rl_core::PluginRegistry>,
            ctx: &ToolContext,
        ) -> Result<(bool, String, String, String, bool, usize, bool)> {
            let js_code = strip_ts_program(code)?;
            self.host_tx
                .send(HostMsg::Exec { js_code })
                .map_err(|_| anyhow::anyhow!("V8 worker thread exited unexpectedly"))?;

            let mut remaining = Duration::from_millis(timeout_ms.max(100));
            let mut total_tool_calls = 0usize;

            loop {
                let start = Instant::now();
                let next_msg = tokio::time::timeout(remaining, self.worker_rx.recv()).await;
                let elapsed = start.elapsed();

                match next_msg {
                    Err(_) => {
                        self.isolate_handle.terminate_execution();
                        let _ = self.host_tx.send(HostMsg::Shutdown);
                        return Ok((
                            false,
                            String::new(),
                            String::new(),
                            format!("TypeScript execution timed out after {timeout_ms}ms"),
                            false,
                            total_tool_calls,
                            true,
                        ));
                    }
                    Ok(None) => {
                        bail!("V8 PTC worker channel closed unexpectedly");
                    }
                    Ok(Some(WorkerMsg::Done {
                        ok,
                        output,
                        return_text,
                        error_text,
                        truncated,
                    })) => {
                        return Ok((
                            ok,
                            output,
                            return_text,
                            error_text,
                            truncated,
                            total_tool_calls,
                            false,
                        ));
                    }
                    Ok(Some(WorkerMsg::ToolBatch(batch))) => {
                        remaining = remaining.saturating_sub(elapsed);
                        if total_tool_calls + batch.len() > max_tool_calls {
                            let err_results = batch
                                .into_iter()
                                .map(|(id, _, _)| {
                                    (
                                        id,
                                        true,
                                        format!(
                                            "tool call limit ({max_tool_calls}) exceeded in a single run_code execution"
                                        ),
                                        "null".to_string(),
                                    )
                                })
                                .collect();
                            let _ = self.host_tx.send(HostMsg::ToolResults(err_results));
                            continue;
                        }
                        total_tool_calls += batch.len();
                        // Deadline clock is PAUSED while Rust host tools execute concurrently.
                        let outcomes = execute_host_tool_batch(registry, ctx, batch).await;
                        self.host_tx
                            .send(HostMsg::ToolResults(outcomes))
                            .map_err(|_| anyhow::anyhow!("V8 worker exited during tool call"))?;
                    }
                }
            }
        }

        pub fn shutdown(&self) {
            self.isolate_handle.terminate_execution();
            let _ = self.host_tx.send(HostMsg::Shutdown);
        }
    }
}

// ============================================================================
// External Node.js Fallback Engine (when compiled without `embedded-v8`)
// ============================================================================

#[cfg(not(feature = "embedded-v8"))]
mod node_engine {
    use super::*;
    use std::process::Stdio;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::process::{Child, ChildStdin, ChildStdout, Command};

    const FRAME_PREFIX: &str = "__DSH_PTC_TS_JSON__:";

    const NODE_WORKER_SCRIPT: &str = r#"
const readline = require("node:readline");
const vm = require("node:vm");
const fs = require("node:fs");
let stripTypes = null;
try {
  const mod = require("node:module");
  if (typeof mod.stripTypeScriptTypes === "function") {
    stripTypes = (src) => mod.stripTypeScriptTypes(src, { mode: "strip" });
  }
} catch (_) {}

const PREFIX = "__DSH_PTC_TS_JSON__:";
const send = (obj) => process.stdout.write(PREFIX + JSON.stringify(obj) + "\n");

const sandbox = vm.createContext({
  __dsh_primary_args_json: process.env.DSH_PTC_PRIMARY_ARGS || "{}",
  __dsh_pending_calls: [],
  __dsh_next_id: 1,
  __dsh_output: "",
  __dsh_truncated: false,
  __dsh_enqueue_tool(name, argsJson) {
    const id = sandbox.__dsh_next_id++;
    sandbox.__dsh_pending_calls.push([id, String(name), String(argsJson)]);
    return id;
  },
  __dsh_emit_output(text) {
    const CAP = 524288;
    const s = String(text);
    if (sandbox.__dsh_output.length < CAP) {
      const rem = CAP - sandbox.__dsh_output.length;
      if (s.length <= rem) sandbox.__dsh_output += s;
      else { sandbox.__dsh_output += s.slice(0, rem); sandbox.__dsh_truncated = true; }
    } else {
      sandbox.__dsh_truncated = true;
    }
  },
  setTimeout,
  clearTimeout,
});

vm.runInContext(process.env.DSH_PTC_TS_BOOTSTRAP || "", sandbox);

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
let waitingResolve = null;

function waitForHostMsg() {
  return new Promise((resolve) => { waitingResolve = resolve; });
}

rl.on("line", (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (waitingResolve) {
    const r = waitingResolve;
    waitingResolve = null;
    r(msg);
  }
});

(async () => {
  while (true) {
    const msg = await waitForHostMsg();
    if (msg.op === "shutdown") break;
    if (msg.op !== "exec") continue;
    sandbox.__dsh_pending_calls = [];
    sandbox.__dsh_output = "";
    sandbox.__dsh_truncated = false;
    try {
      let wrapped = `async function __dsh_ptc_entry__() {\n${msg.code}\n}\n__dsh_ptc_entry__;`;
      if (stripTypes) {
        wrapped = stripTypes(wrapped);
      }
      const fn = vm.runInContext(wrapped, sandbox);
      sandbox.__dsh_start_exec(fn);
      while (true) {
        await new Promise((r) => setImmediate(r));
        if (sandbox.__dsh_pending_calls.length > 0) {
          const batch = sandbox.__dsh_pending_calls.splice(0);
          send({ op: "tool_batch", batch });
          const reply = await waitForHostMsg();
          for (const [id, isErr, content, metaJson] of (reply.results || [])) {
            sandbox.__dsh_settle_tool(id, isErr, content, metaJson);
          }
          continue;
        }
        const st = sandbox.__dsh_exec_state;
        if (st && st.done) {
          send({
            op: "done",
            ok: !!st.ok,
            output: sandbox.__dsh_output,
            return_text: st.returnText || "",
            error_text: st.errorText || "",
            truncated: !!sandbox.__dsh_truncated,
          });
          break;
        }
      }
    } catch (err) {
      send({
        op: "done",
        ok: false,
        output: sandbox.__dsh_output,
        return_text: "",
        error_text: err && err.stack ? err.stack : String(err),
        truncated: !!sandbox.__dsh_truncated,
      });
    }
  }
  process.exit(0);
})();
"#;

    pub fn resolve_node_bin() -> Result<String> {
        for cand in ["node", "/usr/local/bin/node", "/usr/bin/node"] {
            if let Ok(out) = std::process::Command::new(cand)
                .arg("-v")
                .stdin(Stdio::null())
                .output()
                && out.status.success()
            {
                return Ok(cand.to_string());
            }
        }
        bail!(
            "TypeScript PTC requires either `--features embedded-v8` or a local `node` binary in PATH."
        )
    }

    pub struct NodeSessionWorker {
        child: Child,
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
    }

    impl NodeSessionWorker {
        pub async fn spawn(primary_args_json: String, cwd: &Path) -> Result<Self> {
            let node_bin = resolve_node_bin()?;
            let mut cmd = Command::new(&node_bin);
            cmd.arg("-e")
                .arg(NODE_WORKER_SCRIPT)
                .current_dir(cwd)
                .env("DSH_PTC_PRIMARY_ARGS", primary_args_json)
                .env("DSH_PTC_TS_BOOTSTRAP", TS_BOOTSTRAP_JS)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true);
            #[cfg(unix)]
            {
                cmd.process_group(0);
            }
            let mut child = cmd
                .spawn()
                .with_context(|| format!("failed to spawn Node PTC worker ({node_bin})"))?;
            let stdin = child.stdin.take().context("missing node stdin")?;
            let stdout = BufReader::new(child.stdout.take().context("missing node stdout")?);
            Ok(Self {
                child,
                stdin,
                stdout,
            })
        }

        pub async fn exec(
            &mut self,
            code: &str,
            timeout_ms: u64,
            max_tool_calls: usize,
            registry: &Arc<rl_core::PluginRegistry>,
            ctx: &ToolContext,
        ) -> Result<(bool, String, String, String, bool, usize, bool)> {
            let req = json!({ "op": "exec", "code": code });
            self.stdin
                .write_all(format!("{}\n", req).as_bytes())
                .await?;
            self.stdin.flush().await?;

            let mut remaining = Duration::from_millis(timeout_ms.max(100));
            let mut total_tool_calls = 0usize;
            let mut line = String::new();

            loop {
                line.clear();
                let start = Instant::now();
                let read_res =
                    tokio::time::timeout(remaining, self.stdout.read_line(&mut line)).await;
                let elapsed = start.elapsed();

                match read_res {
                    Err(_) => {
                        let _ = self.child.kill().await;
                        return Ok((
                            false,
                            String::new(),
                            String::new(),
                            format!("TypeScript execution timed out after {timeout_ms}ms"),
                            false,
                            total_tool_calls,
                            true,
                        ));
                    }
                    Ok(Ok(0)) => bail!("Node PTC worker exited unexpectedly"),
                    Ok(Err(e)) => bail!("Node PTC read error: {e}"),
                    Ok(Ok(_)) => {
                        let Some(payload) = line.trim_end().strip_prefix(FRAME_PREFIX) else {
                            continue;
                        };
                        let msg: Value = serde_json::from_str(payload)?;
                        match msg.get("op").and_then(|v| v.as_str()) {
                            Some("done") => {
                                return Ok((
                                    msg.get("ok").and_then(|v| v.as_bool()).unwrap_or(false),
                                    msg.get("output")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("")
                                        .to_string(),
                                    msg.get("return_text")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("")
                                        .to_string(),
                                    msg.get("error_text")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("")
                                        .to_string(),
                                    msg.get("truncated")
                                        .and_then(|v| v.as_bool())
                                        .unwrap_or(false),
                                    total_tool_calls,
                                    false,
                                ));
                            }
                            Some("tool_batch") => {
                                remaining = remaining.saturating_sub(elapsed);
                                let batch: Vec<(u64, String, String)> = msg
                                    .get("batch")
                                    .and_then(|v| v.as_array())
                                    .map(|arr| {
                                        arr.iter()
                                            .filter_map(|item| {
                                                let a = item.as_array()?;
                                                Some((
                                                    a.first()?.as_u64()?,
                                                    a.get(1)?.as_str()?.to_string(),
                                                    a.get(2)?.as_str()?.to_string(),
                                                ))
                                            })
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                if total_tool_calls + batch.len() > max_tool_calls {
                                    let err_results: Vec<Value> = batch
                                        .into_iter()
                                        .map(|(id, _, _)| {
                                            json!([
                                                id,
                                                true,
                                                format!(
                                                    "tool call limit ({max_tool_calls}) exceeded"
                                                ),
                                                "null"
                                            ])
                                        })
                                        .collect();
                                    self.stdin
                                        .write_all(
                                            format!("{}\n", json!({ "results": err_results }))
                                                .as_bytes(),
                                        )
                                        .await?;
                                    self.stdin.flush().await?;
                                    continue;
                                }
                                total_tool_calls += batch.len();
                                let outcomes = execute_host_tool_batch(registry, ctx, batch).await;
                                let wire: Vec<Value> = outcomes
                                    .into_iter()
                                    .map(|(id, is_err, content, meta)| {
                                        json!([id, is_err, content, meta])
                                    })
                                    .collect();
                                self.stdin
                                    .write_all(
                                        format!("{}\n", json!({ "results": wire })).as_bytes(),
                                    )
                                    .await?;
                                self.stdin.flush().await?;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        pub async fn shutdown(&mut self) {
            let _ = self.child.kill().await;
        }
    }
}

/// Official-DSH-aligned TypeScript PTC tool (`run_code`).
pub struct PtcTsTool {
    config: PtcConfig,
    registry: RegistryHandle,
    #[cfg(feature = "embedded-v8")]
    sessions: Mutex<HashMap<String, Arc<Mutex<v8_engine::V8SessionWorker>>>>,
    #[cfg(not(feature = "embedded-v8"))]
    sessions: Mutex<HashMap<String, Arc<Mutex<node_engine::NodeSessionWorker>>>>,
}

impl PtcTsTool {
    pub fn new(config: PtcConfig, registry: RegistryHandle) -> Result<Self> {
        #[cfg(not(feature = "embedded-v8"))]
        {
            // Fail loud at registration time if Node.js is absent and V8 is not embedded.
            let _ = node_engine::resolve_node_bin()?;
        }
        Ok(Self {
            config,
            registry,
            sessions: Mutex::new(HashMap::new()),
        })
    }

    pub fn runtime_name(&self) -> &'static str {
        #[cfg(feature = "embedded-v8")]
        {
            "embedded-v8"
        }
        #[cfg(not(feature = "embedded-v8"))]
        {
            "node-subprocess"
        }
    }

    pub async fn shutdown_all(&self) {
        let workers: Vec<_> = {
            let mut guard = self.sessions.lock().await;
            guard.drain().map(|(_, v)| v).collect()
        };
        for w in workers {
            #[cfg(feature = "embedded-v8")]
            {
                w.lock().await.shutdown();
            }
            #[cfg(not(feature = "embedded-v8"))]
            {
                w.lock().await.shutdown().await;
            }
        }
    }
}

#[async_trait]
impl Tool for PtcTsTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "run_code".to_string(),
            description: concat!(
                "Execute a TypeScript program against the available tools. ",
                "Takes `code` (the BODY of an async TypeScript function; erasable syntax only; top-level `await` and `return` work) ",
                "and `description` (a concise 5-10 word summary). ",
                "Call tools as `await tools.name(args)` per the declarations in the system prompt, ",
                "overlap independent read-only calls with `Promise.all([...])`, and show selected output with `inspect(...values)` or `console.log(...)`. ",
                "Assign to `globalThis.<name>` to retain state across calls; host tool calls pause the timeout clock."
            )
            .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The TypeScript program body (async function body; top-level await and return work)."
                    },
                    "description": {
                        "type": "string",
                        "description": "Concise 5-10 word summary of what this program does."
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "description": "Optional active execution timeout in ms (paused while host tools run)."
                    },
                    "reset": {
                        "type": "boolean",
                        "description": "If true, reset the persistent V8/JS runtime context before executing."
                    }
                },
                "required": ["code"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let code = args
            .get("code")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let reset = args.get("reset").and_then(|v| v.as_bool()).unwrap_or(false);
        let timeout_ms = args
            .get("timeout_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(self.config.timeout_ms)
            .clamp(1_000, 600_000);

        if code.trim().is_empty() && !reset {
            return Ok(ToolResult {
                call_id: String::new(),
                name: "run_code".to_string(),
                content: "run_code requires non-empty `code` (or `reset: true`).".to_string(),
                is_error: true,
                metadata: None,
            });
        }

        let Some(reg) = self.registry.upgrade() else {
            bail!("PluginRegistry was dropped before run_code execution");
        };

        if reset {
            let old = self.sessions.lock().await.remove(&ctx.session_id);
            if let Some(w) = old {
                #[cfg(feature = "embedded-v8")]
                w.lock().await.shutdown();
                #[cfg(not(feature = "embedded-v8"))]
                w.lock().await.shutdown().await;
            }
            if code.trim().is_empty() {
                return Ok(ToolResult {
                    call_id: String::new(),
                    name: "run_code".to_string(),
                    content: "(run_code context reset)".to_string(),
                    is_error: false,
                    metadata: Some(json!({ "reset": true, "runtime": self.runtime_name() })),
                });
            }
        }

        let primary_args_json =
            serde_json::to_string(&build_primary_args_map(&reg)).unwrap_or_else(|_| "{}".into());

        let worker_arc = {
            let mut guard = self.sessions.lock().await;
            if let Some(existing) = guard.get(&ctx.session_id) {
                existing.clone()
            } else {
                #[cfg(feature = "embedded-v8")]
                let w = v8_engine::V8SessionWorker::spawn(primary_args_json)?;
                #[cfg(not(feature = "embedded-v8"))]
                let w = node_engine::NodeSessionWorker::spawn(primary_args_json, &ctx.cwd).await?;
                let arc = Arc::new(Mutex::new(w));
                guard.insert(ctx.session_id.clone(), arc.clone());
                arc
            }
        };

        let exec_res = {
            let mut worker = worker_arc.lock().await;
            worker
                .exec(
                    &code,
                    timeout_ms,
                    self.config.max_tool_calls_per_exec,
                    &reg,
                    ctx,
                )
                .await
        };

        let (ok, mut output, return_text, error_text, truncated, tool_calls, timed_out) =
            match exec_res {
                Ok(tuple) => tuple,
                Err(err) => {
                    self.sessions.lock().await.remove(&ctx.session_id);
                    return Ok(ToolResult {
                        call_id: String::new(),
                        name: "run_code".to_string(),
                        content: format!("TypeScript PTC worker error: {err}"),
                        is_error: true,
                        metadata: Some(json!({ "runtime": self.runtime_name(), "crashed": true })),
                    });
                }
            };

        if timed_out {
            self.sessions.lock().await.remove(&ctx.session_id);
        }

        if !return_text.is_empty() {
            if !output.is_empty() && !output.ends_with('\n') {
                output.push('\n');
            }
            output.push_str(&return_text);
            output.push('\n');
        }
        if !ok && !error_text.is_empty() {
            if !output.is_empty() && !output.ends_with('\n') {
                output.push('\n');
            }
            output.push_str(&error_text);
            output.push('\n');
        }

        let max_bytes = self.config.max_output_bytes;
        if output.len() > max_bytes {
            let mut end = max_bytes;
            while end > 0 && !output.is_char_boundary(end) {
                end -= 1;
            }
            output.truncate(end);
            output.push_str(
                "\n...[run_code output truncated; filter or slice data before calling inspect()]",
            );
        }
        if output.trim().is_empty() {
            output = if ok {
                "(run_code completed with no output)".to_string()
            } else {
                "(run_code failed with no error output)".to_string()
            };
        }

        Ok(ToolResult {
            call_id: String::new(),
            name: "run_code".to_string(),
            content: output,
            is_error: !ok,
            metadata: Some(json!({
                "ok": ok,
                "timed_out": timed_out,
                "truncated": truncated,
                "tool_calls": tool_calls,
                "runtime": self.runtime_name(),
            })),
        })
    }
}

/// Official-DSH-aligned TypeScript SDK prompt section rendered in Pure-PTC (`--ptc-lang ts`).
pub struct PtcTsPromptSection {
    registry: RegistryHandle,
}

impl PtcTsPromptSection {
    pub fn new(registry: RegistryHandle) -> Self {
        Self { registry }
    }

    fn json_schema_to_ts(schema: &Value) -> String {
        if let Some(enum_vals) = schema.get("enum").and_then(|v| v.as_array()) {
            let parts: Vec<String> = enum_vals.iter().map(|v| v.to_string()).collect();
            if !parts.is_empty() {
                return parts.join(" | ");
            }
        }
        match schema.get("type").and_then(|v| v.as_str()) {
            Some("string") => "string".to_string(),
            Some("integer" | "number") => "number".to_string(),
            Some("boolean") => "boolean".to_string(),
            Some("array") => {
                let item = schema
                    .get("items")
                    .map(Self::json_schema_to_ts)
                    .unwrap_or_else(|| "unknown".to_string());
                format!("{item}[]")
            }
            Some("object") => {
                let Some(props) = schema.get("properties").and_then(|v| v.as_object()) else {
                    return "Record<string, unknown>".to_string();
                };
                let req: std::collections::HashSet<&str> = schema
                    .get("required")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                    .unwrap_or_default();
                let mut fields = Vec::new();
                for (k, v) in props {
                    let opt = if req.contains(k.as_str()) { "" } else { "?" };
                    fields.push(format!("{k}{opt}: {}", Self::json_schema_to_ts(v)));
                }
                format!("{{ {} }}", fields.join("; "))
            }
            _ => "unknown".to_string(),
        }
    }
}

impl PromptSection for PtcTsPromptSection {
    fn id(&self) -> &str {
        "ptc_ts_sdk"
    }

    fn order(&self) -> i32 {
        20
    }

    fn render(&self, _ctx: &ToolContext) -> Option<String> {
        let reg = self.registry.upgrade()?;
        let mut defs: Vec<ToolDefinition> = reg
            .all_tool_definitions()
            .into_iter()
            .filter(|d| d.name != "run_code")
            .collect();
        defs.sort_by(|a, b| a.name.cmp(&b.name));
        if defs.is_empty() {
            return None;
        }

        let mut out = String::from(concat!(
            "## Writing code for run_code (TypeScript)\n\n",
            "`run_code` is your ONLY direct tool. It executes the body of an async TypeScript function ",
            "(erasable syntax only — top-level `await` and `return` work).\n\n",
            "Inside the program:\n",
            "- Call tools as `await tools.<name>(args)` per the declarations below (arguments must be lossless JSON).\n",
            "- A failed tool call rejects with `ToolCallError` (`err.toolName`, `err.message`) — use `try/catch` to handle and continue.\n",
            "- Overlap independent read-only calls concurrently with `Promise.all([tools.read(...), tools.grep(...)])`; sequence dependent work with `await`.\n",
            "- Show selected output with `inspect(...values)` (or `console.log(...)`). Every successful tool result has `.content` (string), `.metadata`, and top-level metadata fields (e.g. `res.exit_code`); `inspect(res)` prints `res.content` directly.\n",
            "- Store reusable state across `run_code` calls on `globalThis` (e.g. `globalThis.cache = ...`). Host tool calls pause the execution timeout clock.\n\n",
            "```ts\n",
            "declare function inspect(...values: unknown[]): void;\n",
            "declare class ToolCallError extends Error { readonly name: \"ToolCallError\"; readonly toolName: string; }\n",
            "interface ToolOutput { readonly content: string; readonly is_error: false; readonly metadata: Record<string, unknown> | null; readonly [key: string]: unknown; }\n",
            "```\n\n",
            "Program-only SDK bindings:\n"
        ));

        for def in defs {
            let ts_params = Self::json_schema_to_ts(&def.parameters);
            let short_desc: String = def
                .description
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(160)
                .collect();
            out.push_str(&format!(
                "- `tools.{name}: (args: {ts_params}) => Promise<ToolOutput>` — {short_desc}\n",
                name = def.name
            ));
        }

        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_core::PluginRegistry;
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;

    struct DummyLlm;
    #[async_trait]
    impl LlmClient for DummyLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            bail!("unused")
        }
    }

    struct EchoTool;
    #[async_trait]
    impl Tool for EchoTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "echo".into(),
                description: "Echo a message".into(),
                parameters: json!({
                    "type": "object",
                    "properties": { "msg": { "type": "string" } },
                    "required": ["msg"]
                }),
            }
        }
        async fn execute(&self, _ctx: &ToolContext, args: Value) -> Result<ToolResult> {
            let msg = args.get("msg").and_then(|v| v.as_str()).unwrap_or("");
            if msg == "BOOM" {
                return Ok(ToolResult {
                    call_id: String::new(),
                    name: "echo".into(),
                    content: "exploded".into(),
                    is_error: true,
                    metadata: Some(json!({ "exit_code": 2 })),
                });
            }
            Ok(ToolResult {
                call_id: String::new(),
                name: "echo".into(),
                content: format!("ECHO:{msg}"),
                is_error: false,
                metadata: Some(json!({ "exit_code": 0, "len": msg.len() })),
            })
        }
    }

    fn make_ctx() -> ToolContext {
        ToolContext {
            session_id: format!("ts-ptc-{}", uuid::Uuid::new_v4()),
            cwd: std::env::temp_dir(),
            scratch_dir: std::env::temp_dir(),
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(DummyLlm),
            model: "test-model".into(),
            env: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn ts_ptc_runs_typescript_promise_all_state_and_tool_call_error() {
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(EchoTool));
        let handle = RegistryHandle::new();
        let tool = match PtcTsTool::new(PtcConfig::default(), handle.clone()) {
            Ok(t) => Arc::new(t),
            Err(_) if !cfg!(feature = "embedded-v8") => return,
            Err(err) => panic!("embedded-v8 PtcTsTool must initialize: {err}"),
        };
        reg.register_tool(tool.clone());
        let reg = Arc::new(reg);
        handle.bind(&reg);
        let ctx = make_ctx();

        let r1 = tool
            .execute(
                &ctx,
                json!({
                    "code": r#"
                        interface Pair { a: string; b: string; }
                        const [x, y] = await Promise.all([
                            tools.echo({ msg: "alpha" }),
                            tools.echo({ msg: "beta" })
                        ]);
                        const p: Pair = { a: x.content, b: y.content };
                        globalThis.saved = p.a + "|" + p.b + "|exit=" + String(x.exit_code);
                        let caught = "";
                        try {
                            await tools.echo({ msg: "BOOM" });
                        } catch (e: unknown) {
                            const err = e as ToolCallError;
                            caught = err.name + ":" + err.toolName + ":" + err.message;
                        }
                        inspect(globalThis.saved, caught);
                    "#,
                    "description": "Test TS types, Promise.all, state, and ToolCallError"
                }),
            )
            .await
            .unwrap();
        assert!(!r1.is_error, "unexpected error: {}", r1.content);
        assert!(r1.content.contains("ECHO:alpha|ECHO:beta|exit=0"), "got: {}", r1.content);
        assert!(r1.content.contains("ToolCallError:echo:exploded"), "got: {}", r1.content);

        // Verify globalThis persistence across calls.
        let r2 = tool
            .execute(&ctx, json!({ "code": "inspect(globalThis.saved);" }))
            .await
            .unwrap();
        assert!(!r2.is_error);
        assert!(r2.content.contains("ECHO:alpha|ECHO:beta|exit=0"));

        tool.shutdown_all().await;
    }

    #[cfg(feature = "embedded-v8")]
    #[tokio::test]
    async fn embedded_v8_terminates_infinite_loop_cleanly() {
        let mut reg = PluginRegistry::new();
        let handle = RegistryHandle::new();
        let tool = Arc::new(PtcTsTool::new(PtcConfig::default(), handle.clone()).unwrap());
        reg.register_tool(tool.clone());
        let reg = Arc::new(reg);
        handle.bind(&reg);
        let ctx = make_ctx();

        let r = tool
            .execute(
                &ctx,
                json!({ "code": "while (true) {}", "timeout_ms": 1000 }),
            )
            .await
            .unwrap();
        assert!(r.is_error);
        assert!(r.content.contains("timed out"), "got: {}", r.content);
        tool.shutdown_all().await;
    }
}
