//! Session-scoped structured todo list store and model-facing `todo` tool.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use async_trait::async_trait;
use rl_core::{Tool, ToolContext};
use rl_protocol::{ToolDefinition, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const VALID_STATUSES: &[&str] = &["pending", "in_progress", "completed", "cancelled"];

/// One structured task item tracked during an agent rollout.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TodoItem {
    pub id: String,
    pub content: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<String>,
}

/// Thread-safe todo list store shared between [`TodoTool`] and compaction/prompt plugins.
#[derive(Debug, Clone, Default)]
pub struct TodoStore {
    inner: Arc<Mutex<Vec<TodoItem>>>,
}

impl TodoStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn items(&self) -> Vec<TodoItem> {
        self.inner.lock().unwrap().clone()
    }

    pub fn replace(&self, items: Vec<TodoItem>) {
        *self.inner.lock().unwrap() = items;
    }

    /// Format active todo items as concise human/model-readable lines for context compaction.
    pub fn snapshot_lines(&self) -> Vec<String> {
        let guard = self.inner.lock().unwrap();
        guard
            .iter()
            .filter(|item| matches!(item.status.as_str(), "pending" | "in_progress"))
            .map(format_item_line)
            .collect()
    }
}

fn format_item_line(item: &TodoItem) -> String {
    match &item.priority {
        Some(p) if !p.is_empty() => {
            format!("[{}] ({}) [{}] {}", item.status, item.id, p, item.content)
        }
        _ => format!("[{}] ({}) {}", item.status, item.id, item.content),
    }
}

/// Model-facing tool to read or replace the session todo list.
pub struct TodoTool {
    store: TodoStore,
}

impl TodoTool {
    pub fn new(store: TodoStore) -> Self {
        Self { store }
    }
}

#[async_trait]
impl Tool for TodoTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "todo".to_string(),
            description: "Read or update the structured task checklist for this rollout.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["read", "write"],
                        "description": "Whether to read the current todo list or write a full replacement list."
                    },
                    "items": {
                        "type": "array",
                        "description": "Required when action is `write`. Full list of todo items.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string" },
                                "content": { "type": "string" },
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "completed", "cancelled"]
                                },
                                "priority": { "type": "string" }
                            },
                            "required": ["content", "status"]
                        }
                    }
                },
                "required": ["action"]
            }),
        }
    }

    async fn execute(&self, _ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(action) = args.get("action").and_then(|v| v.as_str()) else {
            return Ok(tool_error(
                "Missing required string parameter `action` (`read` or `write`).",
            ));
        };

        match action {
            "read" => {
                let items = self.store.items();
                Ok(render_todo_result(&items))
            }
            "write" => {
                let Some(raw_items) = args.get("items").and_then(|v| v.as_array()) else {
                    return Ok(tool_error(
                        "Action `write` requires an `items` array.",
                    ));
                };

                let mut parsed = Vec::with_capacity(raw_items.len());
                for (idx, item_val) in raw_items.iter().enumerate() {
                    let Some(content) = item_val.get("content").and_then(|v| v.as_str()) else {
                        return Ok(tool_error(&format!(
                            "Todo item at index {idx} is missing string field `content`."
                        )));
                    };
                    if content.trim().is_empty() {
                        return Ok(tool_error(&format!(
                            "Todo item at index {idx} has empty `content`."
                        )));
                    }

                    let Some(status) = item_val.get("status").and_then(|v| v.as_str()) else {
                        return Ok(tool_error(&format!(
                            "Todo item at index {idx} is missing string field `status`."
                        )));
                    };
                    if !VALID_STATUSES.contains(&status) {
                        return Ok(tool_error(&format!(
                            "Invalid status `{status}` at index {idx}; expected one of: {}.",
                            VALID_STATUSES.join(", ")
                        )));
                    }

                    let id = item_val
                        .get("id")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| (idx + 1).to_string());

                    let priority = item_val
                        .get("priority")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);

                    parsed.push(TodoItem {
                        id,
                        content: content.to_string(),
                        status: status.to_string(),
                        priority,
                    });
                }

                self.store.replace(parsed.clone());
                Ok(render_todo_result(&parsed))
            }
            other => Ok(tool_error(&format!(
                "Invalid action `{other}`; expected `read` or `write`."
            ))),
        }
    }
}

fn render_todo_result(items: &[TodoItem]) -> ToolResult {
    let content = if items.is_empty() {
        "No todo items.".to_string()
    } else {
        items.iter().map(format_item_line).collect::<Vec<_>>().join("\n")
    };
    ToolResult {
        call_id: String::new(),
        name: "todo".to_string(),
        content,
        is_error: false,
        metadata: Some(json!({
            "count": items.len(),
            "items": items,
        })),
    }
}

fn tool_error(msg: &str) -> ToolResult {
    ToolResult {
        call_id: String::new(),
        name: "todo".to_string(),
        content: msg.to_string(),
        is_error: true,
        metadata: None,
    }
}
