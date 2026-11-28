use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::Client;
use tuillem_config::ReasoningEffort;

use crate::{
    ChatRequest, ChatResponseStream, ModelInfo, Provider, ProviderError, StreamDelta,
    buffered_sse_stream,
};

const SHOW_TIMEOUT: Duration = Duration::from_secs(5);

/// How a model accepts the `think` request field, learned from `/api/show`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkMode {
    /// Accepts only booleans; any effort level is sent as `think: true`.
    BoolOnly,
    /// Accepts model-defined level strings (`"low"`, `"medium"`, ...).
    StringLevels,
}

pub struct OllamaProvider {
    client: Client,
    base_url: String,
    models: Vec<String>,
    /// Per-model `think` capability learned by `reasoning_efforts` lookups.
    think_modes: Mutex<HashMap<String, ThinkMode>>,
}

impl OllamaProvider {
    pub fn new(base_url: &str, models: Vec<String>) -> Self {
        Self {
            client: Client::new(),
            base_url: base_url.trim_end_matches('/').to_string(),
            models,
            think_modes: Mutex::new(HashMap::new()),
        }
    }

    fn think_mode(&self, model: &str) -> Option<ThinkMode> {
        self.think_modes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(model)
            .copied()
    }
}

#[async_trait]
impl Provider for OllamaProvider {
    async fn send(&self, request: ChatRequest) -> Result<ChatResponseStream, ProviderError> {
        let mut messages = Vec::new();

        // Prepend system message if present.
        if let Some(ref system) = request.system {
            messages.push(serde_json::json!({
                "role": "system",
                "content": system,
            }));
        }

        for msg in &request.messages {
            messages.push(serde_json::json!({
                "role": msg.role,
                "content": msg.content,
            }));
        }

        let mut body = serde_json::json!({
            "model": request.model,
            "messages": messages,
            "stream": true,
        });

        if let Some(temp) = request.temperature {
            body["options"] = serde_json::json!({ "temperature": temp });
        }
        if let Some(effort) = request.reasoning_effort.filter(|e| e.is_set()) {
            if self.think_mode(&request.model) == Some(ThinkMode::BoolOnly) {
                body["think"] = serde_json::json!(true);
            } else {
                body["think"] = serde_json::json!(effort.as_str());
            }
        }

        let url = format!("{}/api/chat", self.base_url);

        let response = self
            .client
            .post(&url)
            .header("content-type", "application/json")
            .body(serde_json::to_string(&body).map_err(|e| ProviderError::Stream(e.to_string()))?)
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let message = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown error".into());
            return Err(ProviderError::Api { status, message });
        }

        // Ollama uses newline-delimited JSON (not SSE).
        let stream = response.bytes_stream();

        Ok(buffered_sse_stream(stream, parse_ollama_line))
    }

    fn models(&self) -> Vec<ModelInfo> {
        self.models
            .iter()
            .map(|id| ModelInfo {
                id: id.clone(),
                name: id.clone(),
                supports_streaming: true,
                supports_thinking: false,
                context_window: None,
            })
            .collect()
    }

    fn name(&self) -> &str {
        "ollama"
    }

    async fn reasoning_efforts(&self, model: &str) -> Vec<ReasoningEffort> {
        // Per-model capabilities; levels aren't cached, but ThinkMode is recorded as a side effect.
        let url = format!("{}/api/show", self.base_url);
        let fut = async {
            let response = self
                .client
                .post(&url)
                .json(&serde_json::json!({ "model": model }))
                .send()
                .await?;
            if !response.status().is_success() {
                return Err(ProviderError::Api {
                    status: response.status().as_u16(),
                    message: "api/show request failed".into(),
                });
            }
            Ok::<serde_json::Value, ProviderError>(response.json().await?)
        };
        match tokio::time::timeout(SHOW_TIMEOUT, fut).await {
            Ok(Ok(docs)) => {
                let (levels, mode) = parse_thinking_capability(&docs);
                if let Some(mode) = mode {
                    self.think_modes
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(model.to_string(), mode);
                }
                levels
            }
            _ => Vec::new(),
        }
    }
}

/// Map `/api/show` `thinking.values` to (effort levels, `think` send mode):
/// named strings map to enum levels; boolean-only values mean on/off thinking
/// (offered as `[Low]`, sent as `think: true`); missing capability yields
/// `(empty, None)` and an unknown send mode.
fn parse_thinking_capability(
    docs: &serde_json::Value,
) -> (Vec<ReasoningEffort>, Option<ThinkMode>) {
    let Some(values) = docs
        .get("thinking")
        .and_then(|t| t.get("values"))
        .and_then(|v| v.as_array())
    else {
        return (Vec::new(), None);
    };
    let mut levels: Vec<ReasoningEffort> = Vec::new();
    let mut bool_only = false;
    for value in values {
        match value {
            serde_json::Value::String(text) => {
                if let Ok(level) = ReasoningEffort::from_str(text)
                    && level.is_set()
                    && !levels.contains(&level)
                {
                    levels.push(level);
                }
            }
            serde_json::Value::Bool(_) => bool_only = true,
            _ => {}
        }
    }
    if !levels.is_empty() {
        (levels, Some(ThinkMode::StringLevels))
    } else if bool_only {
        (vec![ReasoningEffort::Low], Some(ThinkMode::BoolOnly))
    } else {
        (Vec::new(), None)
    }
}

fn parse_ollama_line(line: &str) -> Vec<StreamDelta> {
    // Track <think> block state via thread-local (safe since each stream runs on one task)
    thread_local! {
        static IN_THINK_BLOCK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    let mut deltas = Vec::new();
    let line = line.trim();
    if line.is_empty() {
        return deltas;
    }
    let Ok(obj) = serde_json::from_str::<serde_json::Value>(line) else {
        return deltas;
    };
    let done = obj.get("done").and_then(|d| d.as_bool()).unwrap_or(false);

    if let Some(message) = obj.get("message")
        && let Some(content) = message.get("content").and_then(|c| c.as_str())
        && !content.is_empty()
    {
        // Parse <think>...</think> tags used by reasoning models (DeepSeek, etc.)
        // Always strip tags to prevent them leaking into text; only emit when enabled
        let mut remaining = content;
        while !remaining.is_empty() {
            let in_think = IN_THINK_BLOCK.with(|c| c.get());
            if in_think {
                if let Some(end_pos) = remaining.find("</think>") {
                    let thinking = &remaining[..end_pos];
                    if !thinking.is_empty() {
                        deltas.push(StreamDelta::Thinking(thinking.to_string()));
                    }
                    IN_THINK_BLOCK.with(|c| c.set(false));
                    remaining = &remaining[end_pos + 8..];
                } else {
                    deltas.push(StreamDelta::Thinking(remaining.to_string()));
                    remaining = "";
                }
            } else if let Some(start_pos) = remaining.find("<think>") {
                let text = &remaining[..start_pos];
                if !text.is_empty() {
                    deltas.push(StreamDelta::Text(text.to_string()));
                }
                IN_THINK_BLOCK.with(|c| c.set(true));
                remaining = &remaining[start_pos + 7..];
            } else {
                deltas.push(StreamDelta::Text(remaining.to_string()));
                remaining = "";
            }
        }
    }

    if done {
        IN_THINK_BLOCK.with(|c| c.set(false));
        if let (Some(prompt), Some(eval)) = (
            obj.get("prompt_eval_count").and_then(|v| v.as_u64()),
            obj.get("eval_count").and_then(|v| v.as_u64()),
        ) {
            deltas.push(StreamDelta::Usage {
                input_tokens: prompt,
                output_tokens: eval,
            });
        }
        deltas.push(StreamDelta::Done);
    }
    deltas
}

#[cfg(test)]
mod tests {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::test_utils::chat_request;

    #[tokio::test]
    async fn effort_sets_think_string() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/chat"))
            .respond_with(ResponseTemplate::new(200).set_body_string(""))
            .mount(&server)
            .await;
        let provider = OllamaProvider::new(&server.uri(), vec![]);
        for effort in [
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::Xhigh,
            ReasoningEffort::Max,
        ] {
            let _stream = provider
                .send(chat_request("test-model", Some(effort)))
                .await
                .expect("send failed");
        }
        let received = server.received_requests().await.expect("no requests");
        let levels: Vec<String> = received
            .iter()
            .map(|r| {
                let body: serde_json::Value = serde_json::from_slice(&r.body).unwrap();
                body["think"].as_str().unwrap().to_string()
            })
            .collect();
        assert_eq!(levels, vec!["low", "medium", "xhigh", "max"]);
    }

    #[tokio::test]
    async fn no_effort_adds_no_think_key() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/chat"))
            .respond_with(ResponseTemplate::new(200).set_body_string(""))
            .mount(&server)
            .await;
        let provider = OllamaProvider::new(&server.uri(), vec![]);
        for effort in [None, Some(ReasoningEffort::Default)] {
            let _stream = provider
                .send(chat_request("test-model", effort))
                .await
                .expect("send failed");
        }
        let received = server.received_requests().await.expect("no requests");
        for req in &received {
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            assert!(body.get("think").is_none());
        }
    }

    async fn show_mock_server(payload: serde_json::Value) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .respond_with(ResponseTemplate::new(200).set_body_json(payload))
            .mount(&server)
            .await;
        server
    }

    #[tokio::test]
    async fn reasoning_efforts_named_values() {
        let server =
            show_mock_server(serde_json::json!({ "thinking": { "values": ["low", "medium", "high"], "default": "low" } })).await;
        let provider = OllamaProvider::new(&server.uri(), vec![]);
        assert_eq!(
            provider.reasoning_efforts("test-model").await,
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High
            ]
        );
    }

    #[tokio::test]
    async fn reasoning_efforts_boolean_only_maps_to_low() {
        let server =
            show_mock_server(serde_json::json!({ "thinking": { "values": [true, false] } })).await;
        let provider = OllamaProvider::new(&server.uri(), vec![]);
        assert_eq!(
            provider.reasoning_efforts("test-model").await,
            vec![ReasoningEffort::Low]
        );
    }

    async fn chat_body_for(server: &MockServer) -> serde_json::Value {
        let received = server.received_requests().await.expect("no requests");
        let req = received
            .iter()
            .find(|r| r.url.path() == "/api/chat")
            .expect("chat request should be recorded");
        serde_json::from_slice(&req.body).unwrap()
    }

    async fn thinking_and_chat_mock_server(thinking: serde_json::Value) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "thinking": thinking })),
            )
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/chat"))
            .respond_with(ResponseTemplate::new(200).set_body_string(""))
            .mount(&server)
            .await;
        server
    }

    #[tokio::test]
    async fn bool_only_model_sends_think_true() {
        let server =
            thinking_and_chat_mock_server(serde_json::json!({ "values": [true, false] })).await;
        let provider = OllamaProvider::new(&server.uri(), vec![]);
        // Learn the capability first (coordinator does this on model switch).
        provider.reasoning_efforts("test-model").await;
        let _stream = provider
            .send(chat_request("test-model", Some(ReasoningEffort::Medium)))
            .await
            .expect("send failed");
        assert_eq!(
            chat_body_for(&server).await["think"],
            serde_json::json!(true)
        );
    }

    #[tokio::test]
    async fn string_levels_model_sends_think_string_even_after_lookup() {
        let server = thinking_and_chat_mock_server(serde_json::json!({
            "values": ["low", "medium", "high"]
        }))
        .await;
        let provider = OllamaProvider::new(&server.uri(), vec![]);
        provider.reasoning_efforts("test-model").await;
        let _stream = provider
            .send(chat_request("test-model", Some(ReasoningEffort::High)))
            .await
            .expect("send failed");
        assert_eq!(chat_body_for(&server).await["think"], "high");
    }

    #[tokio::test]
    async fn unknown_model_sends_think_string_without_lookup() {
        let server = thinking_and_chat_mock_server(serde_json::json!({ "values": [true] })).await;
        let provider = OllamaProvider::new(&server.uri(), vec![]);
        // No reasoning_efforts() call: capability unknown, fall back to string.
        let _stream = provider
            .send(chat_request("test-model", Some(ReasoningEffort::Low)))
            .await
            .expect("send failed");
        assert_eq!(chat_body_for(&server).await["think"], "low");
    }

    #[tokio::test]
    async fn reasoning_efforts_no_capability_returns_empty() {
        let server = show_mock_server(serde_json::json!({ "license": "" })).await;
        let provider = OllamaProvider::new(&server.uri(), vec![]);
        assert!(provider.reasoning_efforts("test-model").await.is_empty());
    }

    #[tokio::test]
    async fn reasoning_efforts_error_status_returns_empty() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;
        let provider = OllamaProvider::new(&server.uri(), vec![]);
        assert!(provider.reasoning_efforts("missing-model").await.is_empty());
    }
}
