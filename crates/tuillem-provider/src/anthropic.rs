use std::str::FromStr;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::Client;
use tuillem_config::ReasoningEffort;

use crate::{
    ChatRequest, ChatResponseStream, ModelInfo, Provider, ProviderError, StreamDelta,
    buffered_sse_stream, static_reasoning_efforts,
};

const MODELS_TIMEOUT: Duration = Duration::from_secs(5);

pub struct AnthropicProvider {
    client: Client,
    api_key: String,
    base_url: String,
    models: Vec<String>,
    /// Cached `/v1/models` payload; effort capabilities are model-independent.
    models_cache: tokio::sync::OnceCell<serde_json::Value>,
}

impl AnthropicProvider {
    pub fn new(api_key: &str, base_url: &str, models: Vec<String>) -> Self {
        let models = if models.is_empty() {
            vec!["claude-sonnet-4-20250514".to_string()]
        } else {
            models
        };
        Self {
            client: Client::new(),
            api_key: api_key.to_string(),
            base_url: base_url.trim_end_matches('/').to_string(),
            models,
            models_cache: tokio::sync::OnceCell::new(),
        }
    }

    async fn fetch_models_docs(&self) -> Result<serde_json::Value, ProviderError> {
        let url = format!("{}/models", self.base_url);
        let fut = async {
            let response = self
                .client
                .get(&url)
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", "2023-06-01")
                .send()
                .await?;
            if !response.status().is_success() {
                return Err(ProviderError::Api {
                    status: response.status().as_u16(),
                    message: "models request failed".into(),
                });
            }
            Ok(response.json::<serde_json::Value>().await?)
        };
        tokio::time::timeout(MODELS_TIMEOUT, fut)
            .await
            .map_err(|_| ProviderError::Stream("models request timed out".into()))?
    }
}

/// Extract supported effort levels for `model` from a `/v1/models` payload.
/// Returns `None` when the payload gives no usable information (caller falls
/// back to the static list).
fn parse_effort_levels(docs: &serde_json::Value, model: &str) -> Option<Vec<ReasoningEffort>> {
    let entry = docs
        .get("data")?
        .as_array()?
        .iter()
        .find(|m| m.get("id").and_then(|v| v.as_str()) == Some(model))?;
    let effort = entry.get("capabilities")?.get("effort")?;
    if effort.get("supported").and_then(|v| v.as_bool()) == Some(false) {
        return Some(Vec::new());
    }
    let mut levels = Vec::new();
    if let Some(values) = effort.get("levels").and_then(|v| v.as_array()) {
        for value in values.iter().filter_map(|v| v.as_str()) {
            if let Ok(level) = ReasoningEffort::from_str(value)
                && level.is_set()
                && !levels.contains(&level)
            {
                levels.push(level);
            }
        }
    } else {
        for name in ["low", "medium", "high", "xhigh"] {
            if effort.get(name).and_then(|v| v.as_bool()) == Some(true)
                && let Ok(level) = ReasoningEffort::from_str(name)
            {
                levels.push(level);
            }
        }
    }
    if levels.is_empty() {
        None
    } else {
        Some(levels)
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    async fn send(&self, request: ChatRequest) -> Result<ChatResponseStream, ProviderError> {
        let mut messages = Vec::new();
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
            "max_tokens": request.max_tokens.unwrap_or(4096),
        });

        if let Some(ref system) = request.system {
            body["system"] = serde_json::json!(system);
        }
        if let Some(temp) = request.temperature {
            body["temperature"] = serde_json::json!(temp);
        }
        if request.thinking {
            body["thinking"] = serde_json::json!({
                "type": "enabled",
                "budget_tokens": 10000
            });
            // Extended thinking requires higher max_tokens
            if body["max_tokens"].as_u64().unwrap_or(0) < 16000 {
                body["max_tokens"] = serde_json::json!(16000);
            }
        }
        if let Some(effort) = request.reasoning_effort.filter(|e| e.is_set()) {
            body["output_config"] = serde_json::json!({ "effort": effort.as_str() });
        }

        let url = format!("{}/messages", self.base_url);

        let response = self
            .client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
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

        let stream = response.bytes_stream();

        Ok(buffered_sse_stream(stream, parse_anthropic_line))
    }

    fn models(&self) -> Vec<ModelInfo> {
        self.models
            .iter()
            .map(|id| ModelInfo {
                id: id.clone(),
                name: id.clone(),
                supports_streaming: true,
                supports_thinking: true,
                context_window: Some(200_000),
            })
            .collect()
    }

    fn name(&self) -> &str {
        "anthropic"
    }

    async fn reasoning_efforts(&self, model: &str) -> Vec<ReasoningEffort> {
        let docs = match self
            .models_cache
            .get_or_try_init(|| self.fetch_models_docs())
            .await
        {
            Ok(docs) => docs,
            Err(_) => return static_reasoning_efforts(),
        };
        parse_effort_levels(docs, model).unwrap_or_else(static_reasoning_efforts)
    }
}

fn parse_anthropic_line(line: &str) -> Vec<StreamDelta> {
    let mut deltas = Vec::new();
    let Some(data) = line.strip_prefix("data: ") else {
        return deltas;
    };
    if data == "[DONE]" {
        deltas.push(StreamDelta::Done);
        return deltas;
    }
    let Ok(event) = serde_json::from_str::<serde_json::Value>(data) else {
        return deltas;
    };
    let event_type = event.get("type").and_then(|t| t.as_str());
    match event_type {
        Some("content_block_delta") => {
            if let Some(delta) = event.get("delta") {
                let delta_type = delta.get("type").and_then(|t| t.as_str());
                match delta_type {
                    Some("text_delta") => {
                        if let Some(text) = delta.get("text").and_then(|t| t.as_str()) {
                            deltas.push(StreamDelta::Text(text.to_string()));
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(thinking) = delta.get("thinking").and_then(|t| t.as_str()) {
                            deltas.push(StreamDelta::Thinking(thinking.to_string()));
                        }
                    }
                    _ => {}
                }
            }
        }
        Some("message_delta") => {
            if let Some(usage) = event.get("usage") {
                let input = usage
                    .get("input_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let output = usage
                    .get("output_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                deltas.push(StreamDelta::Usage {
                    input_tokens: input,
                    output_tokens: output,
                });
            }
        }
        Some("message_stop") => {
            deltas.push(StreamDelta::Done);
        }
        _ => {}
    }
    deltas
}

#[cfg(test)]
mod tests {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::ChatMessage;

    fn chat_request(effort: Option<ReasoningEffort>) -> ChatRequest {
        ChatRequest {
            model: "claude-test".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
            }],
            system: None,
            max_tokens: None,
            temperature: None,
            thinking: false,
            reasoning_effort: effort,
        }
    }

    #[tokio::test]
    async fn effort_sets_output_config() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_string("data: [DONE]\n\n"))
            .mount(&server)
            .await;
        let provider = AnthropicProvider::new("k", &server.uri(), vec![]);
        let _stream = provider
            .send(chat_request(Some(ReasoningEffort::High)))
            .await
            .expect("send failed");
        let received = server.received_requests().await.expect("no requests");
        let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(body["output_config"]["effort"], "high");
    }

    #[tokio::test]
    async fn no_effort_adds_no_keys() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_string("data: [DONE]\n\n"))
            .mount(&server)
            .await;
        let provider = AnthropicProvider::new("k", &server.uri(), vec![]);
        for effort in [None, Some(ReasoningEffort::Default)] {
            let _stream = provider
                .send(chat_request(effort))
                .await
                .expect("send failed");
        }
        let received = server.received_requests().await.expect("no requests");
        for req in &received {
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            assert!(body.get("output_config").is_none());
        }
    }

    fn models_payload(effort_caps: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "data": [{ "id": "claude-test", "capabilities": { "effort": effort_caps } }]
        })
    }

    async fn efforts_mock_server(payload: serde_json::Value) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(payload))
            .mount(&server)
            .await;
        server
    }

    #[tokio::test]
    async fn reasoning_efforts_parses_level_flags() {
        let payload = models_payload(serde_json::json!({
            "supported": true, "low": true, "medium": true, "high": true, "max": true
        }));
        let server = efforts_mock_server(payload).await;
        let provider = AnthropicProvider::new("k", &server.uri(), vec![]);
        assert_eq!(
            provider.reasoning_efforts("claude-test").await,
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High
            ]
        );
    }

    #[tokio::test]
    async fn reasoning_efforts_parses_levels_array() {
        let payload = models_payload(serde_json::json!({
            "supported": true, "levels": ["low", "high", "max", "bogus"]
        }));
        let server = efforts_mock_server(payload).await;
        let provider = AnthropicProvider::new("k", &server.uri(), vec![]);
        assert_eq!(
            provider.reasoning_efforts("claude-test").await,
            vec![ReasoningEffort::Low, ReasoningEffort::High]
        );
    }

    #[tokio::test]
    async fn reasoning_efforts_unsupported_returns_empty() {
        let payload = models_payload(serde_json::json!({ "supported": false }));
        let server = efforts_mock_server(payload).await;
        let provider = AnthropicProvider::new("k", &server.uri(), vec![]);
        assert!(provider.reasoning_efforts("claude-test").await.is_empty());
    }

    #[tokio::test]
    async fn reasoning_efforts_unknown_model_falls_back_to_static() {
        let payload = models_payload(serde_json::json!({
            "supported": true, "low": true
        }));
        let server = efforts_mock_server(payload).await;
        let provider = AnthropicProvider::new("k", &server.uri(), vec![]);
        assert_eq!(
            provider.reasoning_efforts("other-model").await,
            static_reasoning_efforts()
        );
    }

    #[tokio::test]
    async fn reasoning_efforts_bad_json_falls_back_to_static() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not json"))
            .mount(&server)
            .await;
        let provider = AnthropicProvider::new("k", &server.uri(), vec![]);
        assert_eq!(
            provider.reasoning_efforts("claude-test").await,
            static_reasoning_efforts()
        );
    }

    #[tokio::test]
    async fn models_response_is_cached() {
        let payload = models_payload(serde_json::json!({
            "supported": true, "low": true
        }));
        let server = efforts_mock_server(payload).await;
        let provider = AnthropicProvider::new("k", &server.uri(), vec![]);
        let _ = provider.reasoning_efforts("claude-test").await;
        let _ = provider.reasoning_efforts("claude-test").await;
        let received = server.received_requests().await.expect("no requests");
        assert_eq!(received.len(), 1);
    }
}
