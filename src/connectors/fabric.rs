//! Connector for Fabric IDE chat history.
//!
//! Fabric is a desktop LLM-based multi-file coding assistant built with Electron.
//! It stores chat history in JSON files under `{project}/.fabric/chats/chat-{id}/`.
//!
//! Discovery model (different from Ryan's PR #33):
//! - Fabric writes `cass-roots.json` to its app-support directory containing
//!   the union of: currently-open project, last-closed project, and recent
//!   tab-history projects. Patched cass reads it and treats those entries as
//!   the authoritative scan_roots list. No directory scanning, no guessing.
//!
//! Parser keeps Ryan's V2 logic: variants, response segments, ISO/unix-ms
//! timestamps. Extends with messageSummary text capture for better recall.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use super::scan::ScanContext;
use super::{Connector, file_modified_since};
use crate::types::{DetectionResult, NormalizedConversation, NormalizedMessage};

pub struct FabricConnector;

impl Default for FabricConnector {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Fabric-specific deserialization
// ============================================================================

/// ~/Library/Application Support/Fabric/cass-roots.json
#[derive(Debug, Deserialize)]
struct CassRootsFile {
    #[serde(default)]
    roots: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct ChatMetadata {
    id: String,
    title: Option<String>,
    #[serde(rename = "createdAt")]
    created_at: Option<i64>,
    #[serde(rename = "updatedAt")]
    updated_at: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct V2Message {
    #[serde(default)]
    #[allow(dead_code)]
    id: String,
    #[serde(rename = "isUser")]
    is_user: bool,
    timestamp: Value,
    #[serde(rename = "messageData")]
    message_data: Value,
}

#[derive(Debug, Deserialize)]
struct UserMsgData {
    #[serde(default)]
    variants: HashMap<String, UserVariant>,
}

#[derive(Debug, Deserialize)]
struct UserVariant {
    text: String,
    #[serde(rename = "isDefault")]
    is_default: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct AssistantMsgData {
    #[serde(rename = "responseContent", default)]
    response_content: Vec<ResponseSegment>,
    #[serde(rename = "messageSummary", default)]
    message_summary: Option<MessageSummary>,
}

#[derive(Debug, Deserialize)]
struct MessageSummary {
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ResponseSegment {
    #[serde(rename = "type")]
    segment_type: String,
    content: Value,
}

// ============================================================================
// Implementation
// ============================================================================

impl FabricConnector {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Resolve `~/Library/Application Support/Fabric/cass-roots.json` per platform.
    fn cass_roots_path() -> Option<PathBuf> {
        let home = dirs::home_dir()?;
        #[cfg(target_os = "macos")]
        {
            Some(home.join("Library/Application Support/Fabric/cass-roots.json"))
        }
        #[cfg(target_os = "windows")]
        {
            Some(home.join("AppData/Roaming/Fabric/cass-roots.json"))
        }
        #[cfg(target_os = "linux")]
        {
            Some(home.join(".config/Fabric/cass-roots.json"))
        }
    }

    /// Read the cass-roots.json file and return a deduped list of project roots.
    /// Returns an empty vec if the file is missing or malformed.
    fn read_roots_from_config() -> Vec<PathBuf> {
        let Some(path) = Self::cass_roots_path() else { return Vec::new(); };
        let Ok(content) = fs::read_to_string(&path) else { return Vec::new(); };
        let parsed: CassRootsFile = match serde_json::from_str(&content) {
            Ok(p) => p,
            Err(_) => return Vec::new(),
        };
        let mut set = HashSet::new();
        let mut out = Vec::new();
        for r in parsed.roots {
            let p = PathBuf::from(r);
            if Self::is_fabric_project(&p) && set.insert(p.clone()) {
                out.push(p);
            }
        }
        out
    }

    fn is_fabric_project(path: &PathBuf) -> bool {
        let fabric_dir = path.join(".fabric");
        let chats_dir = fabric_dir.join("chats");
        fabric_dir.is_dir() && chats_dir.is_dir()
    }

    fn extract_user_text(message_data: &Value) -> Option<String> {
        let data: UserMsgData = serde_json::from_value(message_data.clone()).ok()?;
        if let Some((_, v)) = data.variants.iter().find(|(_, v)| v.is_default == Some(true)) {
            return Some(v.text.clone());
        }
        if let Some(v) = data.variants.get("original") {
            return Some(v.text.clone());
        }
        data.variants.values().next().map(|v| v.text.clone())
    }

    fn extract_assistant_text(message_data: &Value) -> Option<String> {
        let data: AssistantMsgData = serde_json::from_value(message_data.clone()).ok()?;
        let mut parts: Vec<String> = Vec::new();
        if let Some(ref summary) = data.message_summary {
            if let Some(ref t) = summary.text {
                if !t.trim().is_empty() {
                    parts.push(format!("[Summary] {t}"));
                }
            }
        }
        for seg in &data.response_content {
            if let Some(t) = Self::flatten_response_segment(seg) {
                if !t.is_empty() { parts.push(t); }
            }
        }
        if parts.is_empty() { None } else { Some(parts.join("\n\n")) }
    }

    fn flatten_response_segment(seg: &ResponseSegment) -> Option<String> {
        match seg.segment_type.as_str() {
            "raw_text" => seg.content.as_str().map(|s| s.to_string()),
            "reasoning_block" => {
                let reasoning = seg.content.get("reasoningText")?;
                let arr = reasoning.as_array()?;
                let parts: Vec<String> = arr.iter()
                    .filter_map(|item| item.get("body").and_then(|b| b.as_str()))
                    .map(|s| s.to_string())
                    .collect();
                if parts.is_empty() { None } else { Some(format!("[Reasoning]\n{}", parts.join("\n"))) }
            }
            "code_block" => {
                let text = seg.content.get("text").and_then(|t| t.as_str())?;
                let lang = seg.content.get("language").and_then(|l| l.as_str()).unwrap_or("");
                Some(format!("```{lang}\n{text}\n```"))
            }
            "file_edit" => {
                let filename = seg.content.get("filename").and_then(|f| f.as_str()).unwrap_or("unknown");
                let content = seg.content.get("editContent").and_then(|c| c.as_str()).unwrap_or("");
                Some(format!("[File Edit: {filename}]\n{content}"))
            }
            "terminal_command" | "bash_command" => {
                let text = seg.content.get("text").and_then(|t| t.as_str())?;
                Some(format!("```bash\n{text}\n```"))
            }
            // Lightly capture tool events: name + short result text so the
            // index can find "I called Read on path X" later.
            "tool_event" | "tool_group" | "tool" => {
                let name = seg.content.get("toolName").and_then(|v| v.as_str())
                    .or_else(|| seg.content.get("name").and_then(|v| v.as_str()))
                    .unwrap_or("tool");
                let result = seg.content.get("resultText").or_else(|| seg.content.get("result"))
                    .and_then(|v| v.as_str()).unwrap_or("");
                let truncated: String = result.chars().take(280).collect();
                if truncated.trim().is_empty() { Some(format!("[Tool: {name}]")) }
                else { Some(format!("[Tool: {name}] {truncated}")) }
            }
            _ => seg.content.as_str().map(|s| s.to_string())
                .or_else(|| seg.content.get("text").and_then(|t| t.as_str()).map(|s| s.to_string())),
        }
    }

    fn parse_timestamp(value: &Value) -> Option<i64> {
        crate::connectors::parse_timestamp(value)
    }

    fn parse_chat(
        chat_dir: &PathBuf,
        chat_id: &str,
        project_path: &PathBuf,
        since_ts: Option<i64>,
    ) -> Option<NormalizedConversation> {
        let messages_path = chat_dir.join("chat_messages.json");
        if !file_modified_since(&messages_path, since_ts) { return None; }
        let messages_content = fs::read_to_string(&messages_path).ok()?;
        // Transparently decrypt a Fabric encrypted-chat envelope (issue #3274);
        // a no-op for legacy plaintext, and compiled out without the `fabric` feature.
        #[cfg(feature = "fabric")]
        let messages_content = super::fabric_crypto::maybe_decrypt(&messages_content);
        let raw_messages: Vec<V2Message> = serde_json::from_str(&messages_content).ok()?;
        if raw_messages.is_empty() { return None; }
        let mut normalized: Vec<NormalizedMessage> = Vec::new();
        for (idx, m) in raw_messages.iter().enumerate() {
            let role = if m.is_user { "user" } else { "assistant" }.to_string();
            let content = if m.is_user {
                Self::extract_user_text(&m.message_data)
            } else {
                Self::extract_assistant_text(&m.message_data)
            };
            let Some(content) = content else { continue };
            if content.trim().is_empty() { continue; }
            normalized.push(NormalizedMessage {
                idx: idx as i64,
                role,
                author: None,
                created_at: Self::parse_timestamp(&m.timestamp),
                content,
                extra: json!({}),
                snippets: Vec::new(),
                invocations: Vec::new(),
            });
        }
        if normalized.is_empty() { return None; }
        let started_at = raw_messages.first().and_then(|m| Self::parse_timestamp(&m.timestamp));
        let ended_at = raw_messages.last().and_then(|m| Self::parse_timestamp(&m.timestamp));

        let metadata_path = chat_dir.join("chat_metadata.json");
        let chat_metadata: Option<ChatMetadata> = fs::read_to_string(&metadata_path).ok()
            .and_then(|c| serde_json::from_str(&c).ok());
        let title = chat_metadata.as_ref().and_then(|m| m.title.clone()).or_else(|| {
            raw_messages.iter().find(|m| m.is_user)
                .and_then(|m| Self::extract_user_text(&m.message_data))
                .map(|t| {
                    let first = t.lines().next().unwrap_or(&t);
                    if first.len() > 100 { format!("{}...", &first[..97]) } else { first.to_string() }
                })
        });
        Some(NormalizedConversation {
            agent_slug: "fabric".to_string(),
            workspace: Some(project_path.clone()),
            external_id: Some(chat_id.to_string()),
            title,
            source_path: messages_path,
            started_at,
            ended_at,
            metadata: json!({}),
            messages: normalized,
        })
    }
}

impl Connector for FabricConnector {
    fn detect(&self) -> DetectionResult {
        let mut evidence = Vec::new();
        if let Some(p) = Self::cass_roots_path() {
            if p.is_file() {
                evidence.push(format!("Found Fabric cass-roots.json: {}", p.display()));
            }
        }
        let roots = Self::read_roots_from_config();
        for r in &roots {
            evidence.push(format!("Found Fabric project: {}", r.display()));
        }
        DetectionResult { detected: !roots.is_empty(), evidence, root_paths: roots }
    }

    fn scan(&self, ctx: &ScanContext) -> Result<Vec<NormalizedConversation>> {
        // Explicit scan_roots from cass config take precedence; otherwise read
        // cass-roots.json. We deliberately do NOT walk common directories.
        let roots: Vec<PathBuf> = if ctx.use_default_detection() {
            Self::read_roots_from_config()
        } else {
            ctx.scan_roots.iter().map(|r| r.path.clone()).collect()
        };
        let mut conversations = Vec::new();
        for project_path in roots {
            if !Self::is_fabric_project(&project_path) { continue; }
            let chats_dir = project_path.join(".fabric").join("chats");
            let Ok(entries) = fs::read_dir(&chats_dir) else { continue };
            for entry in entries.filter_map(|e| e.ok()) {
                let chat_dir = entry.path();
                if !chat_dir.is_dir() { continue; }
                let dir_name = chat_dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let Some(chat_id) = dir_name.strip_prefix("chat-") else { continue };
                if let Some(conv) = Self::parse_chat(&chat_dir, chat_id, &project_path, ctx.since_ts) {
                    conversations.push(conv);
                }
            }
        }
        tracing::info!(conversations = conversations.len(), "fabric scan complete");
        Ok(conversations)
    }
}

#[cfg(all(test, feature = "fabric"))]
mod scan_tests {
    use super::FabricConnector;
    use crate::connectors::Connector;
    use crate::connectors::scan::{ScanContext, ScanRoot};
    use std::fs;
    use std::path::PathBuf;

    // Same TS-generated fixture as fabric_crypto's tests (envelope.ts format).
    const ENVELOPE: &str = r#"{"fabricEnc":1,"alg":"A256GCM","iv":"l5fhhxsjnOf4et2I","ct":"sLnAh9F4K28bDt5F8SKYAwUUak9WzwUswCFOIJAu4T5MDPSEi8aeL6f/qYlub486P8u+mdR2WiMht2Cpt5lW+y2fm+Qny5P14hc/3Q7ogK9IizDX4PPupuSD922be5bYkCU7UgosADWmBL51lgzjefpzG/OBmnsEw4kPMLuUZ8NbyUEvKPpftZvaqD+dihzjtwOE","sig":"OE/zPqfTxz9WW56VrkXPMDx92y/sjBSx1TB1ntUIW3Ua7IhTyOjSDiZALLiKYCcUSfmjFcLv3aPAFNHxMbICCQ=="}"#;
    const NEEDLE: &str = "FIXTURE_NEEDLE_8ea00ad9";

    // End-to-end: the connector reads an ENCRYPTED chat file off disk and returns
    // DECRYPTED normalized messages — the exact input the indexer consumes. The key
    // is read from env (set by the shell running the test, Option 1), so this runs
    // only when FABRIC_CHAT_* is provided and skips cleanly otherwise.
    #[test]
    fn scan_decrypts_encrypted_chat_into_normalized_messages() {
        if std::env::var("FABRIC_CHAT_CONTENT_KEY").is_err() {
            eprintln!("skip: FABRIC_CHAT_CONTENT_KEY not set");
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let project = tmp.path().join("proj");
        let chat_dir = project.join(".fabric").join("chats").join("chat-abc123def");
        fs::create_dir_all(&chat_dir).unwrap();
        fs::write(chat_dir.join("chat_messages.json"), ENVELOPE).unwrap();

        let ctx = ScanContext::with_roots(PathBuf::new(), vec![ScanRoot::local(project)], None);
        let convs = FabricConnector::new().scan(&ctx).expect("scan ok");

        assert_eq!(convs.len(), 1, "expected exactly one conversation");
        let joined: String = convs[0]
            .messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            joined.contains(NEEDLE),
            "decrypted message content must contain the needle, got: {joined}"
        );
    }
}
