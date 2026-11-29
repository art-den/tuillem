use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tracing::{debug, error, info};

use tuillem_config::ReasoningEffort;
use tuillem_db::Db;
use tuillem_db::messages::{NewBlock, NewMessage};
use tuillem_plugin::PluginHost;
use tuillem_provider::{ChatMessage, ChatRequest, Provider, StreamDelta, static_reasoning_efforts};

use crate::actions::{Action, BlockView, Event, MessageView, SearchResultView, SessionSummary};

pub struct Coordinator {
    db: Db,
    providers: HashMap<String, Arc<dyn Provider>>,
    plugin_host: PluginHost,
    current_provider: String,
    current_model: String,
    system_prompt: Option<String>,
    thinking_enabled: bool,
    reasoning_effort: ReasoningEffort,
    effort_defaults: HashMap<String, ReasoningEffort>,
    active_session_id: Option<String>,
    cancel_flag: Arc<AtomicBool>,
}

/// Outer safety net for capability lookups. Provider impls apply their own
/// ~5 s timeouts, so their provider-specific fallback wins; this only guards
/// against a provider that hangs.
const EFFORTS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

impl Coordinator {
    pub fn new(
        db: Db,
        providers: HashMap<String, Arc<dyn Provider>>,
        plugin_host: PluginHost,
        default_provider: String,
        default_model: String,
        system_prompt: Option<String>,
        effort_defaults: HashMap<String, ReasoningEffort>,
    ) -> Self {
        let reasoning_effort = effort_defaults
            .get(&default_provider)
            .copied()
            .unwrap_or(ReasoningEffort::Default);
        Self {
            db,
            providers,
            plugin_host,
            current_provider: default_provider,
            current_model: default_model,
            system_prompt,
            thinking_enabled: false,
            reasoning_effort,
            effort_defaults,
            active_session_id: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Get a handle to the cancel flag. Set to true to cancel active streaming.
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.cancel_flag.clone()
    }

    pub async fn run(
        mut self,
        mut action_rx: mpsc::UnboundedReceiver<Action>,
        event_tx: mpsc::UnboundedSender<Event>,
    ) {
        info!("Coordinator run() started, waiting for actions...");
        // On startup, load sessions and select the most recent one
        let mut seeded = false;
        if let Ok(sessions_with_preview) = self.db.list_sessions_with_preview() {
            debug!(
                "Loaded {} existing sessions from DB",
                sessions_with_preview.len()
            );
            let summaries: Vec<SessionSummary> = sessions_with_preview
                .iter()
                .map(|(s, preview)| session_to_summary(s, preview.clone()))
                .collect();
            let _ = event_tx.send(Event::SessionsLoaded {
                sessions: summaries,
            });
            if let Some((first, _)) = sessions_with_preview.first() {
                self.active_session_id = Some(first.id.clone());
                let _ = event_tx.send(Event::SessionSelected {
                    id: first.id.clone(),
                });
                self.send_messages_loaded(&first.id, &event_tx);
                seeded = self.restore_session_model(&first.id, &event_tx);
            }
        }
        // Seed the UI with the effort levels of the initial model
        // (the restore above already spawned a lookup if it applied).
        if !seeded {
            self.spawn_efforts_lookup(
                self.current_provider.clone(),
                self.current_model.clone(),
                &event_tx,
            );
        }

        while let Some(action) = action_rx.recv().await {
            debug!("Coordinator received action: {:?}", action);
            match action {
                Action::CreateSession { title } => match self.db.create_session(&title) {
                    Ok(session) => {
                        self.active_session_id = Some(session.id.clone());
                        let _ = event_tx.send(Event::SessionCreated {
                            id: session.id.clone(),
                            title: session.title,
                        });
                        let _ = event_tx.send(Event::MessagesLoaded {
                            messages: Vec::new(),
                        });
                    }
                    Err(e) => {
                        error!("Failed to create session: {e}");
                    }
                },

                Action::SelectSession { id } => {
                    self.active_session_id = Some(id.clone());
                    let _ = event_tx.send(Event::SessionSelected { id: id.clone() });
                    self.send_messages_loaded(&id, &event_tx);
                    self.restore_session_model(&id, &event_tx);
                }

                Action::DeleteSession { id } => {
                    if let Err(e) = self.db.delete_session(&id) {
                        error!("Failed to delete session: {e}");
                    } else {
                        if self.active_session_id.as_deref() == Some(&id) {
                            self.active_session_id = None;
                        }
                        let _ = event_tx.send(Event::SessionDeleted { id });
                    }
                }

                Action::RenameSession { id, title } => {
                    if let Err(e) = self.db.update_session_title(&id, &title) {
                        error!("Failed to rename session: {e}");
                    } else {
                        let _ = event_tx.send(Event::SessionRenamed { id, title });
                    }
                }

                Action::AddTag { session_id, tag } => {
                    if let Err(e) = self.db.add_session_tag(&session_id, &tag) {
                        error!("Failed to add tag: {e}");
                    } else {
                        self.send_sessions_loaded(&event_tx);
                    }
                }

                Action::RemoveTag { session_id, tag } => {
                    if let Err(e) = self.db.remove_session_tag(&session_id, &tag) {
                        error!("Failed to remove tag: {e}");
                    } else {
                        self.send_sessions_loaded(&event_tx);
                    }
                }

                Action::SendMessage { content } => {
                    debug!(
                        "SendMessage: content='{}', active_session={:?}",
                        &content[..content.len().min(50)],
                        self.active_session_id
                    );
                    // Auto-create a session if none is active
                    if self.active_session_id.is_none() {
                        let title = truncate_for_title(&content);
                        match self.db.create_session(&title) {
                            Ok(session) => {
                                self.active_session_id = Some(session.id.clone());
                                let _ = event_tx.send(Event::SessionCreated {
                                    id: session.id.clone(),
                                    title: session.title,
                                });
                            }
                            Err(e) => {
                                error!("Failed to auto-create session: {e}");
                                let _ = event_tx.send(Event::ResponseError {
                                    error: format!("Failed to create session: {e}"),
                                });
                                continue;
                            }
                        }
                    }
                    let Some(session_id) = self.active_session_id.clone() else {
                        error!("No active session after auto-create attempt");
                        continue;
                    };
                    self.handle_send_message(&session_id, &content, &event_tx)
                        .await;
                }

                Action::CancelStream => {
                    debug!("CancelStream received");
                    self.cancel_flag.store(true, Ordering::Relaxed);
                }

                Action::RegenerateLastResponse => {
                    if let Some(session_id) = self.active_session_id.clone() {
                        self.handle_regenerate(&session_id, &event_tx).await;
                    }
                }

                Action::SwitchModel { provider, model } => {
                    self.apply_model_switch(provider, model, &event_tx);
                }

                Action::SetThinking { enabled } => {
                    self.thinking_enabled = enabled;
                }

                Action::SetReasoningEffort { effort } => {
                    debug!("SetReasoningEffort: {effort:?}");
                    self.reasoning_effort = effort;
                    let _ = event_tx.send(Event::ReasoningEffortChanged { effort });
                }

                Action::Search { query } => match self.db.search_messages(&query) {
                    Ok(results) => {
                        let views = results
                            .into_iter()
                            .map(|r| SearchResultView {
                                session_id: r.session_id,
                                session_title: r.session_title,
                                snippet: r.content_snippet,
                            })
                            .collect();
                        let _ = event_tx.send(Event::SearchResults { results: views });
                    }
                    Err(e) => {
                        error!("Search failed: {e}");
                    }
                },

                Action::ConfirmToolCall { approved: _ } => {
                    // TODO: handle tool call confirmation
                }

                Action::SaveTranscript => {
                    if let Some(ref session_id) = self.active_session_id {
                        self.handle_save_transcript(session_id);
                    }
                }

                Action::Quit => {
                    info!("Quit action received, shutting down coordinator");
                    break;
                }
            }
        }
    }

    async fn handle_send_message(
        &self,
        session_id: &str,
        content: &str,
        event_tx: &mpsc::UnboundedSender<Event>,
    ) {
        debug!(
            "handle_send_message: session={}, provider={}, model={}",
            session_id, self.current_provider, self.current_model
        );
        // 1. Store user message in DB
        let user_msg = NewMessage {
            session_id,
            role: "user",
            content: Some(content),
            model_id: None,
            provider_name: None,
            parent_message_id: None,
        };
        let user_blocks = [NewBlock {
            block_type: "text",
            content,
            sequence: 0,
        }];
        if let Err(e) = self.db.create_message(&user_msg, &user_blocks) {
            error!("Failed to store user message: {e}");
            let _ = event_tx.send(Event::ResponseError {
                error: format!("Failed to store message: {e}"),
            });
            return;
        }

        debug!("User message stored, reloading messages for UI");
        // Show user message immediately in the UI
        self.send_messages_loaded(session_id, event_tx);

        // Signal that we're about to stream
        let _ = event_tx.send(Event::StreamStarted);

        // 2. Build ChatRequest from history
        let request = match self.build_chat_request(session_id, event_tx) {
            Some(r) => r,
            None => return,
        };

        // 3. Stream the response
        debug!(
            "Calling provider.send() with {} messages",
            request.messages.len()
        );
        if let Some(msg_id) = self.stream_response(session_id, request, event_tx).await {
            // 4. Save model/provider to session metadata
            let meta = serde_json::json!({
                "provider": self.current_provider,
                "model": self.current_model,
            });
            let _ = self
                .db
                .update_session_metadata(session_id, &meta.to_string());

            // 5. Auto-rename session if this is the first exchange
            let _ = msg_id;
            self.maybe_auto_rename_session(session_id, event_tx).await;
        }
    }

    async fn handle_regenerate(&self, session_id: &str, event_tx: &mpsc::UnboundedSender<Event>) {
        // Find the last assistant message and delete it
        let messages = match self.db.get_session_messages(session_id) {
            Ok(m) => m,
            Err(_) => return,
        };

        // Find last assistant message
        let last_assistant = messages
            .iter()
            .rev()
            .find(|m| m.role.as_str() == "assistant");

        if let Some(msg) = last_assistant {
            debug!("Regenerating: deleting last assistant message {}", msg.id);
            let _ = self.db.delete_message(&msg.id);
        } else {
            debug!("Regenerate: no assistant message to delete");
            return;
        }

        // Verify there is a user message to regenerate from
        let has_user = messages.iter().rev().any(|m| m.role.as_str() == "user");

        if !has_user {
            return;
        }

        // Reload messages (without the deleted assistant response)
        self.send_messages_loaded(session_id, event_tx);

        // Signal streaming start
        let _ = event_tx.send(Event::StreamStarted);

        // Build ChatRequest from updated history
        let request = match self.build_chat_request(session_id, event_tx) {
            Some(r) => r,
            None => return,
        };

        // Stream the response (no auto-rename or metadata save for regenerate)
        self.stream_response(session_id, request, event_tx).await;
    }

    /// Build a `ChatRequest` from the current session's message history.
    /// Returns `None` (and sends an error event) on failure.
    fn build_chat_request(
        &self,
        session_id: &str,
        event_tx: &mpsc::UnboundedSender<Event>,
    ) -> Option<ChatRequest> {
        let db_messages = match self.db.get_session_messages(session_id) {
            Ok(msgs) => msgs,
            Err(e) => {
                error!("Failed to load messages: {e}");
                let _ = event_tx.send(Event::ResponseError {
                    error: format!("Failed to load message history: {e}"),
                });
                return None;
            }
        };

        let chat_messages: Vec<ChatMessage> = db_messages
            .iter()
            .filter(|m| m.role.as_str() == "user" || m.role.as_str() == "assistant")
            .map(|m| ChatMessage {
                role: m.role.as_str().to_string(),
                content: m.content.clone().unwrap_or_default(),
            })
            .collect();

        Some(ChatRequest {
            model: self.current_model.clone(),
            messages: chat_messages,
            system: self.system_prompt.clone(),
            max_tokens: None,
            temperature: None,
            thinking: self.thinking_enabled,
            // Thinking is the master switch; providers turn thinking=false into an explicit disable.
            reasoning_effort: self
                .thinking_enabled
                .then_some(self.reasoning_effort)
                .filter(|e| e.is_set()),
        })
    }

    /// Stream a response from the provider, store it, and notify the UI.
    /// Returns the message ID if successful, `None` if cancelled or failed.
    async fn stream_response(
        &self,
        session_id: &str,
        request: ChatRequest,
        event_tx: &mpsc::UnboundedSender<Event>,
    ) -> Option<String> {
        // Look up the provider
        let provider = match self.providers.get(&self.current_provider) {
            Some(p) => p,
            None => {
                debug!(
                    "Provider '{}' not found in providers map (available: {:?})",
                    self.current_provider,
                    self.providers.keys().collect::<Vec<_>>()
                );
                let _ = event_tx.send(Event::ResponseError {
                    error: format!(
                        "Provider '{}' not found (available: {:?})",
                        self.current_provider,
                        self.providers.keys().collect::<Vec<_>>()
                    ),
                });
                return None;
            }
        };

        // Capture input size before request is moved, for fallback token estimation
        let request_input_chars: usize = request
            .messages
            .iter()
            .map(|m| m.content.len())
            .sum::<usize>()
            + request.system.as_ref().map_or(0, |s| s.len());

        let mut stream = match provider.send(request).await {
            Ok(s) => {
                debug!("Provider returned stream successfully");
                s
            }
            Err(e) => {
                error!("Provider.send() failed: {e}");
                let _ = event_tx.send(Event::ResponseError {
                    error: format!("Provider error: {e}"),
                });
                return None;
            }
        };

        // Stream through deltas (check cancel flag each iteration)
        self.cancel_flag.store(false, Ordering::Relaxed);
        let mut full_text = String::new();
        let mut full_thinking = String::new();
        let mut input_tokens: u64 = 0;
        let mut output_tokens: u64 = 0;
        let start = std::time::Instant::now();
        let mut cancelled = false;

        while let Some(result) = stream.next().await {
            if self.cancel_flag.load(Ordering::Relaxed) {
                debug!("Stream cancelled by user");
                cancelled = true;
                break;
            }
            match result {
                Ok(delta) => match delta {
                    StreamDelta::Text(text) => {
                        let _ = event_tx.send(Event::StreamDelta { text: text.clone() });
                        full_text.push_str(&text);
                    }
                    StreamDelta::Thinking(text) => {
                        let _ = event_tx.send(Event::ThinkingDelta { text: text.clone() });
                        full_thinking.push_str(&text);
                    }
                    StreamDelta::Usage {
                        input_tokens: i,
                        output_tokens: o,
                    } => {
                        input_tokens = i;
                        output_tokens = o;
                    }
                    StreamDelta::ToolCallStart { name, .. } => {
                        let requires_confirm = self.plugin_host.requires_confirmation(&name);
                        let _ = event_tx.send(Event::ToolCallRequested {
                            tool_name: name,
                            input: serde_json::Value::Null,
                            requires_confirm,
                        });
                    }
                    StreamDelta::Done => break,
                    _ => {}
                },
                Err(e) => {
                    let _ = event_tx.send(Event::ResponseError {
                        error: format!("Stream error: {e}"),
                    });
                    return None;
                }
            }
        }

        let latency_ms = start.elapsed().as_millis() as i64;

        // Fallback: estimate tokens from text length if provider didn't report usage
        // Rough heuristic: ~4 chars per token for English text
        let mut estimated = false;
        if output_tokens == 0 && !full_text.is_empty() {
            output_tokens = (full_text.len() as u64) / 4;
            estimated = true;
        }
        if input_tokens == 0 && request_input_chars > 0 {
            input_tokens = (request_input_chars as u64) / 4;
            estimated = true;
        }

        if cancelled {
            // Store partial response if we got any text
            if !full_text.is_empty() {
                full_text.push_str("\n\n*[response cancelled]*");
            }
            let _ = event_tx.send(Event::StreamDone {
                message_id: String::new(),
                tokens_in: input_tokens,
                tokens_out: output_tokens,
                latency_ms: start.elapsed().as_millis() as u64,
                estimated,
            });
            if full_text.is_empty() {
                self.send_messages_loaded(session_id, event_tx);
                return None;
            }
        }

        // Store assistant message with blocks
        let mut blocks = Vec::new();
        let mut seq = 0;
        if !full_text.is_empty() {
            blocks.push(NewBlock {
                block_type: "text",
                content: &full_text,
                sequence: seq,
            });
            seq += 1;
        }
        if !full_thinking.is_empty() && self.thinking_enabled {
            blocks.push(NewBlock {
                block_type: "thinking",
                content: &full_thinking,
                sequence: seq,
            });
        }

        let assistant_msg = NewMessage {
            session_id,
            role: "assistant",
            content: if full_text.is_empty() {
                None
            } else {
                Some(&full_text)
            },
            model_id: Some(&self.current_model),
            provider_name: Some(&self.current_provider),
            parent_message_id: None,
        };

        match self.db.create_message(&assistant_msg, &blocks) {
            Ok(msg) => {
                if input_tokens > 0 || output_tokens > 0 {
                    let _ = self.db.update_message_usage(
                        &msg.id,
                        input_tokens as i64,
                        output_tokens as i64,
                        latency_ms,
                    );
                }

                let _ = event_tx.send(Event::StreamDone {
                    message_id: msg.id.clone(),
                    tokens_in: input_tokens,
                    tokens_out: output_tokens,
                    latency_ms: start.elapsed().as_millis() as u64,
                    estimated,
                });
                self.send_messages_loaded(session_id, event_tx);
                self.send_sessions_loaded(event_tx);
                Some(msg.id)
            }
            Err(e) => {
                error!("Failed to store assistant message: {e}");
                let _ = event_tx.send(Event::ResponseError {
                    error: format!("Failed to store response: {e}"),
                });
                None
            }
        }
    }

    async fn maybe_auto_rename_session(
        &self,
        session_id: &str,
        event_tx: &mpsc::UnboundedSender<Event>,
    ) {
        // Check if title needs auto-renaming
        let session = match self.db.get_session(session_id) {
            Ok(s) => s,
            Err(e) => {
                debug!("Auto-rename: failed to load session: {e}");
                return;
            }
        };

        // Only rename sessions with auto-generated titles
        let title = &session.title;
        let messages = match self.db.get_session_messages(session_id) {
            Ok(m) => m,
            Err(_) => return,
        };
        let first_user = messages
            .iter()
            .find(|m| m.role.as_str() == "user")
            .and_then(|m| m.content.as_deref())
            .unwrap_or("");
        let is_auto_title = title == "New Chat" || title == truncate_for_title(first_user).as_str();
        if !is_auto_title {
            debug!("Auto-rename: skipping, title '{}' looks user-set", title);
            return;
        }

        debug!("Auto-rename: title '{}' needs renaming", title);

        // Get context from last user + assistant exchange
        let user_content = messages
            .iter()
            .rev()
            .find(|m| m.role.as_str() == "user")
            .and_then(|m| m.content.as_deref())
            .unwrap_or("");
        let assistant_content = messages
            .iter()
            .rev()
            .find(|m| m.role.as_str() == "assistant")
            .and_then(|m| m.content.as_deref())
            .unwrap_or("");

        // Ask the model to generate a title
        let provider = match self.providers.get(&self.current_provider) {
            Some(p) => p,
            None => return,
        };

        let summary_request = ChatRequest {
            model: self.current_model.clone(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: format!(
                    "Summarize this conversation in 3-6 words for a sidebar title. Reply with ONLY the title, no quotes, no punctuation at the end.\n\nUser: {}\nAssistant: {}",
                    user_content.chars().take(200).collect::<String>(),
                    assistant_content.chars().take(200).collect::<String>()
                ),
            }],
            system: Some("You generate short conversation titles. Reply with ONLY the title text — no quotes, no markdown, no explanation, no punctuation at the end.".to_string()),
            max_tokens: Some(50),
            temperature: Some(0.3),
            // Titles never need reasoning; endpoints may send an explicit disable.
            thinking: false,
            reasoning_effort: None,
        };

        debug!("Auto-renaming session, requesting title from model");
        match provider.send(summary_request).await {
            Ok(mut stream) => {
                let mut text = String::new();
                let mut thinking = String::new();
                while let Some(result) = stream.next().await {
                    match result {
                        Ok(StreamDelta::Text(t)) => text.push_str(&t),
                        Ok(StreamDelta::Thinking(t)) => thinking.push_str(&t),
                        Ok(StreamDelta::Done) => break,
                        Err(e) => {
                            debug!("Auto-rename stream error: {e}");
                            break;
                        }
                        _ => {}
                    }
                }

                // Use text if available, otherwise try last line of thinking
                // (thinking models often put reasoning first, answer last)
                let raw_title = if !text.trim().is_empty() {
                    text
                } else if !thinking.trim().is_empty() {
                    // Take the last non-empty line of thinking as the title
                    thinking
                        .lines()
                        .rev()
                        .find(|l| !l.trim().is_empty())
                        .unwrap_or("")
                        .to_string()
                } else {
                    String::new()
                };

                // Clean up: strip quotes, markdown, newlines
                let title = raw_title
                    .trim()
                    .trim_matches('"')
                    .trim_matches('\'')
                    .trim_matches('`')
                    .trim_start_matches('#')
                    .trim_start_matches('*')
                    .trim_end_matches('*')
                    .replace('\n', " ")
                    .trim()
                    .to_string();

                if !title.is_empty() && title.chars().count() < 80 {
                    debug!("Auto-rename: '{}'", title);
                    if self.db.update_session_title(session_id, &title).is_ok() {
                        let _ = event_tx.send(Event::SessionRenamed {
                            id: session_id.to_string(),
                            title: title.clone(),
                        });
                    }
                } else {
                    // Fallback: use truncated first user message as title
                    debug!(
                        "Auto-rename: model returned unusable title '{}', using fallback",
                        title
                    );
                    let fallback = truncate_for_title(user_content);
                    if fallback != session.title
                        && self.db.update_session_title(session_id, &fallback).is_ok()
                    {
                        let _ = event_tx.send(Event::SessionRenamed {
                            id: session_id.to_string(),
                            title: fallback,
                        });
                    }
                }
            }
            Err(e) => {
                debug!("Auto-rename request failed: {e}");
                // Fallback on error too
                let fallback = truncate_for_title(user_content);
                if fallback != session.title
                    && self.db.update_session_title(session_id, &fallback).is_ok()
                {
                    let _ = event_tx.send(Event::SessionRenamed {
                        id: session_id.to_string(),
                        title: fallback,
                    });
                }
            }
        }
    }

    fn handle_save_transcript(&self, session_id: &str) {
        let session = match self.db.get_session(session_id) {
            Ok(s) => s,
            Err(e) => {
                error!("SaveTranscript: failed to load session: {e}");
                return;
            }
        };
        let messages = match self.db.get_session_messages(session_id) {
            Ok(m) => m,
            Err(e) => {
                error!("SaveTranscript: failed to load messages: {e}");
                return;
            }
        };

        let title_slug: String = session
            .title
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let timestamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
        let filename = format!("tuillem-{}-{}.md", title_slug, timestamp);

        let downloads = dirs::download_dir().unwrap_or_else(|| {
            dirs::home_dir()
                .map(|h| h.join("Downloads"))
                .unwrap_or_else(|| std::path::PathBuf::from("."))
        });
        let path = downloads.join(&filename);

        let mut content = format!("# {}\n\n", session.title);
        for m in &messages {
            let role_label = match m.role.as_str() {
                "user" => "**User**",
                "assistant" => "**Assistant**",
                _ => "**System**",
            };
            content.push_str(&format!("## {}\n\n", role_label));
            if let Some(ref text) = m.content {
                content.push_str(text);
                content.push_str("\n\n");
            }
        }

        match std::fs::write(&path, &content) {
            Ok(_) => {
                info!("Transcript saved to {}", path.display());
            }
            Err(e) => {
                error!("SaveTranscript: failed to write file: {e}");
            }
        }
    }

    /// Returns whether a model switch (and capability lookup) was applied.
    fn restore_session_model(
        &mut self,
        session_id: &str,
        event_tx: &mpsc::UnboundedSender<Event>,
    ) -> bool {
        if let Ok(session) = self.db.get_session(session_id)
            && let Some(meta) = &session.metadata
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(meta)
        {
            let mut provider = self.current_provider.clone();
            if let Some(p) = v["provider"].as_str()
                && self.providers.contains_key(p)
            {
                provider = p.to_string();
            }
            let mut model = self.current_model.clone();
            if let Some(m) = v["model"].as_str() {
                model = m.to_string();
            }
            debug!("Restored session model: {provider}:{model}");
            self.apply_model_switch(provider, model, event_tx);
            return true;
        }
        false
    }

    /// Single mutation point for provider/model changes (SwitchModel action,
    /// session restore). Resets effort to the new provider's config default on
    /// provider change and re-queries the supported effort levels.
    fn apply_model_switch(
        &mut self,
        provider: String,
        model: String,
        event_tx: &mpsc::UnboundedSender<Event>,
    ) {
        let provider_changed = provider != self.current_provider;
        self.current_provider = provider.clone();
        self.current_model = model.clone();
        if provider_changed {
            self.reasoning_effort = self
                .effort_defaults
                .get(&provider)
                .copied()
                .unwrap_or(ReasoningEffort::Default);
            let _ = event_tx.send(Event::ReasoningEffortChanged {
                effort: self.reasoning_effort,
            });
        }
        let _ = event_tx.send(Event::ModelSwitched { provider, model });
        // Keep the current provider/model's effort state alive across the switch.
        self.spawn_efforts_lookup(
            self.current_provider.clone(),
            self.current_model.clone(),
            event_tx,
        );
    }

    fn spawn_efforts_lookup(
        &self,
        provider: String,
        model: String,
        event_tx: &mpsc::UnboundedSender<Event>,
    ) {
        let Some(provider_impl) = self.providers.get(&provider).cloned() else {
            debug!("No provider '{provider}' for effort lookup");
            return;
        };
        let event_tx = event_tx.clone();
        tokio::spawn(async move {
            let levels = match tokio::time::timeout(
                EFFORTS_LOOKUP_TIMEOUT,
                provider_impl.reasoning_efforts(&model),
            )
            .await
            {
                Ok(levels) => levels,
                Err(_) => static_reasoning_efforts(),
            };
            debug!("Effort levels for {provider}/{model}: {:?}", levels);
            let _ = event_tx.send(Event::EffortsChanged {
                provider,
                model,
                levels,
            });
        });
    }

    fn send_messages_loaded(&self, session_id: &str, event_tx: &mpsc::UnboundedSender<Event>) {
        match self.db.get_session_messages(session_id) {
            Ok(msgs) => {
                let views = msgs.into_iter().map(|m| message_to_view(&m)).collect();
                let _ = event_tx.send(Event::MessagesLoaded { messages: views });
            }
            Err(e) => {
                error!("Failed to load messages: {e}");
            }
        }
    }

    /// Refresh the full sessions list (with previews) and send to UI.
    /// Uses a single query to fetch sessions + last message preview.
    fn send_sessions_loaded(&self, event_tx: &mpsc::UnboundedSender<Event>) {
        if let Ok(sessions_with_preview) = self.db.list_sessions_with_preview() {
            let summaries = sessions_with_preview
                .iter()
                .map(|(s, preview)| session_to_summary(s, preview.clone()))
                .collect();
            let _ = event_tx.send(Event::SessionsLoaded {
                sessions: summaries,
            });
        }
    }
}

fn truncate_for_title(content: &str) -> String {
    let first_line = content.lines().next().unwrap_or(content);
    if first_line.chars().count() > 60 {
        let truncated: String = first_line.chars().take(57).collect();
        format!("{}...", truncated)
    } else {
        first_line.to_string()
    }
}

fn session_to_summary(
    s: &tuillem_db::sessions::Session,
    preview: Option<String>,
) -> SessionSummary {
    // Parse last model from metadata JSON
    let last_model = s.metadata.as_deref().and_then(|m| {
        serde_json::from_str::<serde_json::Value>(m)
            .ok()
            .and_then(|v| v["model"].as_str().map(|s| s.to_string()))
    });

    SessionSummary {
        id: s.id.clone(),
        title: s.title.clone(),
        updated_at: s.updated_at.to_rfc3339(),
        tags: s.tags.clone(),
        preview: preview.map(|p| {
            let trimmed = p.trim();
            if trimmed.chars().count() > 60 {
                let truncated: String = trimmed.chars().take(57).collect();
                format!("{}...", truncated)
            } else {
                trimmed.to_string()
            }
        }),
        last_model,
    }
}

fn message_to_view(m: &tuillem_db::messages::Message) -> MessageView {
    MessageView {
        id: m.id.clone(),
        role: m.role.as_str().to_string(),
        content: m.content.clone(),
        model_id: m.model_id.clone(),
        provider_name: m.provider_name.clone(),
        blocks: m
            .blocks
            .iter()
            .map(|b| BlockView {
                block_type: b.block_type.as_str().to_string(),
                content: b.content.clone(),
                compressed: b.compressed,
            })
            .collect(),
        token_usage_in: m.token_usage_in,
        token_usage_out: m.token_usage_out,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use tuillem_config::ReasoningEffort;
    use tuillem_db::Db;
    use tuillem_plugin::PluginHost;
    use tuillem_provider::{ChatResponseStream, ModelInfo, Provider, ProviderError};

    use super::*;

    /// Provider that records incoming requests and returns an empty stream.
    struct RecordingProvider {
        name: &'static str,
        requests: Arc<Mutex<Vec<ChatRequest>>>,
    }

    #[async_trait::async_trait]
    impl Provider for RecordingProvider {
        async fn send(&self, request: ChatRequest) -> Result<ChatResponseStream, ProviderError> {
            self.requests.lock().unwrap().push(request);
            let empty = futures::stream::empty::<Result<StreamDelta, ProviderError>>();
            Ok(Box::pin(empty) as ChatResponseStream)
        }

        fn models(&self) -> Vec<ModelInfo> {
            Vec::new()
        }

        fn name(&self) -> &str {
            self.name
        }
    }

    fn setup(
        provider_names: &[&'static str],
        defaults: &[(&str, ReasoningEffort)],
    ) -> (Coordinator, Vec<Arc<Mutex<Vec<ChatRequest>>>>) {
        let mut providers: HashMap<String, Arc<dyn Provider>> = HashMap::new();
        let mut recorders = Vec::new();
        for name in provider_names {
            let rec = Arc::new(Mutex::new(Vec::new()));
            providers.insert(
                (*name).to_string(),
                Arc::new(RecordingProvider {
                    name,
                    requests: rec.clone(),
                }) as Arc<dyn Provider>,
            );
            recorders.push(rec);
        }
        let effort_defaults = defaults
            .iter()
            .map(|(k, v)| (k.to_string(), *v))
            .collect::<HashMap<_, _>>();
        let db = Db::open_in_memory().expect("in-memory db");
        let coordinator = Coordinator::new(
            db,
            providers,
            PluginHost::new(Vec::new()),
            provider_names[0].to_string(),
            "m1".to_string(),
            None,
            effort_defaults,
        );
        (coordinator, recorders)
    }

    fn spawn_coordinator(
        coordinator: Coordinator,
        action_rx: mpsc::UnboundedReceiver<Action>,
        event_tx: mpsc::UnboundedSender<Event>,
    ) {
        // Mirrors production wiring: Coordinator is !Send (rusqlite), so it
        // runs on a dedicated thread with a private current-thread runtime.
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("coordinator runtime");
            rt.block_on(coordinator.run(action_rx, event_tx));
        });
    }

    /// Runs the coordinator until `pred` matches an event (other events dropped).
    async fn next_event_matching(
        rx: &mut mpsc::UnboundedReceiver<Event>,
        pred: impl Fn(&Event) -> bool,
    ) -> Event {
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .expect("timed out waiting for event")
                .expect("event channel closed");
            if pred(&ev) {
                return ev;
            }
        }
    }

    /// Waits for a recorded request whose user message has the given content
    /// (other requests, e.g. auto-rename summaries, are ignored).
    async fn request_with_content(
        rec: &Arc<Mutex<Vec<ChatRequest>>>,
        content: &str,
    ) -> ChatRequest {
        for _ in 0..100 {
            let found = rec
                .lock()
                .unwrap()
                .iter()
                .find(|r| r.messages.iter().any(|m| m.content == content))
                .cloned();
            if let Some(req) = found {
                return req;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("provider received no request with content {content:?}");
    }

    #[tokio::test]
    async fn set_reasoning_effort_updates_state_and_emits_event() {
        let (coordinator, _) = setup(&["p1"], &[]);
        let (action_tx, action_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        spawn_coordinator(coordinator, action_rx, event_tx);

        action_tx
            .send(Action::SetReasoningEffort {
                effort: ReasoningEffort::High,
            })
            .unwrap();
        let ev = next_event_matching(&mut event_rx, |e| {
            matches!(e, Event::ReasoningEffortChanged { .. })
        })
        .await;
        assert!(matches!(
            ev,
            Event::ReasoningEffortChanged {
                effort: ReasoningEffort::High
            }
        ));
    }

    #[tokio::test]
    async fn provider_switch_resets_effort_to_new_default() {
        let (coordinator, _) = setup(&["p1", "p2"], &[("p2", ReasoningEffort::High)]);
        let (action_tx, action_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        spawn_coordinator(coordinator, action_rx, event_tx);

        action_tx
            .send(Action::SetReasoningEffort {
                effort: ReasoningEffort::Low,
            })
            .unwrap();
        next_event_matching(&mut event_rx, |e| {
            matches!(
                e,
                Event::ReasoningEffortChanged {
                    effort: ReasoningEffort::Low
                }
            )
        })
        .await;

        action_tx
            .send(Action::SwitchModel {
                provider: "p2".to_string(),
                model: "m2".to_string(),
            })
            .unwrap();
        let ev = next_event_matching(&mut event_rx, |e| {
            matches!(e, Event::ReasoningEffortChanged { .. })
        })
        .await;
        assert!(matches!(
            ev,
            Event::ReasoningEffortChanged {
                effort: ReasoningEffort::High
            }
        ));
    }

    #[tokio::test]
    async fn provider_switch_same_provider_keeps_effort() {
        let (coordinator, _) = setup(&["p1"], &[("p1", ReasoningEffort::Medium)]);
        let (action_tx, action_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        spawn_coordinator(coordinator, action_rx, event_tx);

        action_tx
            .send(Action::SwitchModel {
                provider: "p1".to_string(),
                model: "other".to_string(),
            })
            .unwrap();
        // ModelSwitched arrives with no ReasoningEffortChanged in between.
        let ev = next_event_matching(&mut event_rx, |e| {
            matches!(
                e,
                Event::ModelSwitched { .. } | Event::ReasoningEffortChanged { .. }
            )
        })
        .await;
        assert!(matches!(ev, Event::ModelSwitched { .. }));
    }

    #[tokio::test]
    async fn request_carries_config_default_effort() {
        let (coordinator, recorders) = setup(&["p1"], &[("p1", ReasoningEffort::Medium)]);
        let (action_tx, action_rx) = mpsc::unbounded_channel();
        let (event_tx, _event_rx) = mpsc::unbounded_channel();
        spawn_coordinator(coordinator, action_rx, event_tx);

        action_tx
            .send(Action::SetThinking { enabled: true })
            .unwrap();
        action_tx
            .send(Action::SendMessage {
                content: "hello".to_string(),
            })
            .unwrap();
        let req = request_with_content(&recorders[0], "hello").await;
        assert_eq!(req.reasoning_effort, Some(ReasoningEffort::Medium));
        assert_eq!(req.model, "m1");
    }

    #[tokio::test]
    async fn effort_not_sent_when_thinking_disabled() {
        let (coordinator, recorders) = setup(&["p1"], &[("p1", ReasoningEffort::High)]);
        let (action_tx, action_rx) = mpsc::unbounded_channel();
        let (event_tx, _event_rx) = mpsc::unbounded_channel();
        spawn_coordinator(coordinator, action_rx, event_tx);

        // thinking stays disabled: effort must not reach the request
        action_tx
            .send(Action::SendMessage {
                content: "hello".to_string(),
            })
            .unwrap();
        let req = request_with_content(&recorders[0], "hello").await;
        assert_eq!(req.reasoning_effort, None);

        // enabling thinking makes the same effort take effect in requests
        action_tx
            .send(Action::SetThinking { enabled: true })
            .unwrap();
        action_tx
            .send(Action::SendMessage {
                content: "again".to_string(),
            })
            .unwrap();
        let req = request_with_content(&recorders[0], "again").await;
        assert_eq!(req.reasoning_effort, Some(ReasoningEffort::High));
    }

    #[tokio::test]
    async fn default_effort_sends_no_effort_key() {
        let (coordinator, recorders) = setup(&["p1"], &[]);
        let (action_tx, action_rx) = mpsc::unbounded_channel();
        let (event_tx, _event_rx) = mpsc::unbounded_channel();
        spawn_coordinator(coordinator, action_rx, event_tx);

        action_tx
            .send(Action::SendMessage {
                content: "hello".to_string(),
            })
            .unwrap();
        let req = request_with_content(&recorders[0], "hello").await;
        assert_eq!(req.reasoning_effort, None);
    }

    #[tokio::test]
    async fn startup_seeds_efforts_for_initial_model() {
        let (coordinator, _) = setup(&["p1"], &[]);
        let (_action_tx, action_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        spawn_coordinator(coordinator, action_rx, event_tx);

        let ev =
            next_event_matching(&mut event_rx, |e| matches!(e, Event::EffortsChanged { .. })).await;
        match ev {
            Event::EffortsChanged {
                provider,
                model,
                levels,
            } => {
                assert_eq!(provider, "p1");
                assert_eq!(model, "m1");
                // RecordingProvider uses the trait default: the static list.
                assert_eq!(
                    levels,
                    vec![
                        ReasoningEffort::Minimal,
                        ReasoningEffort::Low,
                        ReasoningEffort::Medium,
                        ReasoningEffort::High,
                        ReasoningEffort::Xhigh,
                        ReasoningEffort::Max,
                    ]
                );
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }
}
