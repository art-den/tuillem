use async_trait::async_trait;
use reqwest::Client;

use crate::{
    ChatRequest, ChatResponseStream, ModelInfo, Provider, ProviderError, StreamDelta,
    buffered_sse_stream,
};

const REASONING_EFFORT_NONE: &str = "none";

pub struct OpenAiProvider {
    provider_name: String,
    client: Client,
    api_key: String,
    base_url: String,
    models: Vec<String>,
    send_reasoning_none: bool,
}

impl OpenAiProvider {
    pub fn new(
        name: &str,
        api_key: &str,
        base_url: &str,
        models: Vec<String>,
        send_reasoning_none: bool,
    ) -> Self {
        Self {
            provider_name: name.to_string(),
            client: Client::new(),
            api_key: api_key.to_string(),
            base_url: base_url.trim_end_matches('/').to_string(),
            models,
            send_reasoning_none,
        }
    }
}

#[async_trait]
impl Provider for OpenAiProvider {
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
            "stream_options": { "include_usage": true },
        });

        if let Some(max_tokens) = request.max_tokens {
            body["max_tokens"] = serde_json::json!(max_tokens);
        }
        if let Some(temp) = request.temperature {
            body["temperature"] = serde_json::json!(temp);
        }
        // Thinking off => explicit disable; an absent param does not disable
        // reasoning-by-default servers (vLLM, llama.cpp).
        let effort: Option<&str> = if request.thinking {
            request
                .reasoning_effort
                .filter(|e| e.is_set())
                .map(|e| e.as_str())
        } else if self.send_reasoning_none {
            Some(REASONING_EFFORT_NONE)
        } else {
            None
        };
        if let Some(effort) = effort {
            if self.provider_name == "openrouter" {
                body["reasoning"] = serde_json::json!({ "effort": effort });
            } else {
                body["reasoning_effort"] = serde_json::json!(effort);
            }
        }

        let url = format!("{}/chat/completions", self.base_url);

        let response = self
            .client
            .post(&url)
            .bearer_auth(&self.api_key)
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

        Ok(buffered_sse_stream(stream, parse_openai_line))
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
        &self.provider_name
    }
}

fn parse_openai_line(line: &str) -> Vec<StreamDelta> {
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
    if let Some(choices) = event.get("choices").and_then(|c| c.as_array())
        && let Some(choice) = choices.first()
    {
        if let Some(delta) = choice.get("delta") {
            // Reasoning/thinking content (OpenAI o-series, LM Studio, etc.)
            if let Some(reasoning) = delta
                .get("reasoning_content")
                .and_then(|c| c.as_str())
                .filter(|s| !s.is_empty())
            {
                deltas.push(StreamDelta::Thinking(reasoning.to_string()));
            }
            // Regular content
            if let Some(content) = delta
                .get("content")
                .and_then(|c| c.as_str())
                .filter(|s| !s.is_empty())
            {
                deltas.push(StreamDelta::Text(content.to_string()));
            }
        }
        if let Some(finish) = choice.get("finish_reason").and_then(|f| f.as_str())
            && finish == "stop"
        {
            deltas.push(StreamDelta::Done);
        }
    }
    if let Some(usage) = event.get("usage") {
        let input = usage
            .get("prompt_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let output = usage
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        if input > 0 || output > 0 {
            deltas.push(StreamDelta::Usage {
                input_tokens: input,
                output_tokens: output,
            });
        }
    }
    deltas
}

#[cfg(test)]
mod tests {
    use tuillem_config::ReasoningEffort;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::test_utils::chat_request;

    async fn mock_chat_server() -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string("data: [DONE]\n\n"))
            .mount(&server)
            .await;
        server
    }

    async fn sent_body(
        provider_name: &str,
        effort: Option<ReasoningEffort>,
        thinking: bool,
        send_none: bool,
    ) -> serde_json::Value {
        let server = mock_chat_server().await;
        let provider = OpenAiProvider::new(provider_name, "k", &server.uri(), vec![], send_none);
        let mut request = chat_request("test-model", effort);
        request.thinking = thinking;
        let _stream = provider.send(request).await.expect("send failed");
        let received = server.received_requests().await.expect("no requests");
        serde_json::from_slice(&received[0].body).expect("body should be JSON")
    }

    #[tokio::test]
    async fn openai_sends_flat_reasoning_effort() {
        let body = sent_body("openai", Some(ReasoningEffort::Medium), true, true).await;
        assert_eq!(body["reasoning_effort"], "medium");
        assert!(body.get("reasoning").is_none());
    }

    #[tokio::test]
    async fn openrouter_sends_nested_reasoning_effort() {
        let body = sent_body("openrouter", Some(ReasoningEffort::Xhigh), true, true).await;
        assert_eq!(body["reasoning"]["effort"], "xhigh");
        assert!(body.get("reasoning_effort").is_none());
    }

    #[tokio::test]
    async fn thinking_on_no_effort_adds_no_keys() {
        let body = sent_body("openai", None, true, true).await;
        assert!(body.get("reasoning_effort").is_none());
        assert!(body.get("reasoning").is_none());
    }

    #[tokio::test]
    async fn thinking_on_default_effort_adds_no_keys() {
        let body = sent_body("openai", Some(ReasoningEffort::Default), true, true).await;
        assert!(body.get("reasoning_effort").is_none());
        assert!(body.get("reasoning").is_none());
    }

    #[tokio::test]
    async fn thinking_off_sends_flat_reasoning_none() {
        let body = sent_body("openai", None, false, true).await;
        assert_eq!(body["reasoning_effort"], "none");
        assert!(body.get("reasoning").is_none());
    }

    #[tokio::test]
    async fn thinking_off_sends_nested_reasoning_none() {
        let body = sent_body("openrouter", None, false, true).await;
        assert_eq!(body["reasoning"]["effort"], "none");
        assert!(body.get("reasoning_effort").is_none());
    }

    #[tokio::test]
    async fn thinking_off_wins_over_set_effort() {
        let body = sent_body("openai", Some(ReasoningEffort::High), false, true).await;
        assert_eq!(body["reasoning_effort"], "none");
    }

    #[tokio::test]
    async fn send_reasoning_none_off_adds_no_keys() {
        let body = sent_body("openai", None, false, false).await;
        assert!(body.get("reasoning_effort").is_none());
        assert!(body.get("reasoning").is_none());
    }
}
