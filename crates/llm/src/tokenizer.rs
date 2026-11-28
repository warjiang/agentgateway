use std::borrow::Cow;

use serde_json::Value;
use tiktoken::CoreBpe;
use unicode_normalization::{UnicodeNormalization, is_nfc};

use crate::types::{NormalizedMessage, NormalizedMessagePartType};

/// Estimates input tokens for any model by counting the request content.
///
/// Models whose vocabulary ships with `tiktoken` (DeepSeek, GLM, Kimi, Qwen, MiniMax) are counted
/// with it, which matches their providers' counts. Everything else is counted with o200k:
/// Claude's tokenizers produce more tokens than o200k for the same text (about 1.3x, and about
/// 1.6x from Claude 4.7), and Claude adds a hidden system prompt of about 600 tokens when tools
/// are defined. Other providers land close to o200k on English text.
pub fn num_tokens<'a>(
	model: &str,
	messages: &[NormalizedMessage],
	tools: impl IntoIterator<Item = &'a Value>,
) -> u64 {
	let vocab = Vocabulary::for_model(model);
	let mut content = 0;
	for part in messages.iter().flat_map(|m| &m.parts) {
		content += match part.r#type {
			NormalizedMessagePartType::Text => part
				.text
				.as_deref()
				.map_or(0, |t| vocab.count_with_special_tokens(t)),
			NormalizedMessagePartType::ToolCall => {
				part.name.as_deref().map_or(0, |n| vocab.count(n))
					+ part.arguments.as_ref().map_or(0, |a| count_json(&vocab, a))
			},
			NormalizedMessagePartType::ToolResult => part
				.content
				.as_ref()
				.map_or(0, |c| count_strings(&vocab, c)),
			// Providers drop reasoning from earlier turns, and its signatures would dominate the count.
			NormalizedMessagePartType::Reasoning => 0,
		};
	}
	let mut has_tools = false;
	for tool in tools {
		has_tools = true;
		content += count_json(&vocab, tool);
	}

	let claude = claude_version(model);
	let multiplier = match claude {
		Some(version) if version >= (4, 7) => 1.6,
		Some(_) => 1.3,
		None => 1.0,
	};
	let mut tokens = (content as f64 * multiplier).round() as u64 + 4 * messages.len() as u64 + 3;
	if claude.is_some() && has_tools {
		tokens += 600;
	}
	tokens
}

/// Counts generated text, such as streamed output, with the model's vocabulary.
pub fn count_text(model: &str, text: &str) -> u64 {
	Vocabulary::for_model(model).count(text) as u64
}

/// Counts a JSON value as it would be serialized; strings are counted without quotes, matching
/// OpenAI's string-encoded tool call arguments.
fn count_json(vocab: &Vocabulary, value: &Value) -> usize {
	match value {
		Value::String(s) => vocab.count(s),
		v => vocab.count(&v.to_string()),
	}
}

/// Counts only the string leaves of a JSON value, so tool result blocks like
/// `[{"type":"text","text":"..."}]` cost about what their text does.
fn count_strings(vocab: &Vocabulary, value: &Value) -> usize {
	match value {
		Value::String(s) => vocab.count(s),
		Value::Array(items) => items.iter().map(|v| count_strings(vocab, v)).sum(),
		Value::Object(fields) => fields.values().map(|v| count_strings(vocab, v)).sum(),
		_ => 0,
	}
}

/// The vocabulary a model's text is counted with.
struct Vocabulary {
	bpe: &'static CoreBpe,
	/// The model's official tokenizer NFC-normalizes text before encoding it.
	nfc: bool,
}

impl Vocabulary {
	/// The model's own vocabulary when `tiktoken` has it, otherwise o200k.
	fn for_model(model: &str) -> Self {
		// Drop route or organization prefixes like `openrouter/` or `deepseek-ai/`.
		let name = model.rsplit('/').next().unwrap_or(model);
		tiktoken::model_to_encoding(name)
			.and_then(|encoding| Some((encoding, tiktoken::get_encoding(encoding)?)))
			.map_or_else(Self::o200k, |(encoding, bpe)| Self {
				bpe,
				nfc: matches!(encoding, "qwen2" | "qwen3_5" | "minimax_m2"),
			})
	}

	fn o200k() -> Self {
		Self {
			bpe: o200k_base(),
			nfc: false,
		}
	}

	fn count(&self, text: &str) -> usize {
		self.bpe.count(&self.normalize(text))
	}

	fn count_with_special_tokens(&self, text: &str) -> usize {
		self.bpe.count_with_special_tokens(&self.normalize(text))
	}

	fn normalize<'a>(&self, text: &'a str) -> Cow<'a, str> {
		if self.nfc && !is_nfc(text) {
			Cow::Owned(text.nfc().collect())
		} else {
			Cow::Borrowed(text)
		}
	}
}

/// Parses the (major, minor) version out of Claude model names in any provider's naming scheme,
/// e.g. `claude-opus-4-7`, `claude-3-5-sonnet-20241022`, `us.anthropic.claude-sonnet-4-5-v1:0`,
/// `claude-opus-4@20250514`. A name without a version is treated as an older model.
fn claude_version(model: &str) -> Option<(u32, u32)> {
	let rest = &model[model.find("claude")? + "claude".len()..];
	let is_version = |s: &&str| (1..=2).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit());
	let mut segments = rest
		.split(['-', '.', '@', ':', '_'])
		.skip_while(|s| !is_version(s));
	let major = segments.next().map_or(0, |s| s.parse().unwrap_or(0));
	let minor = segments
		.next()
		.filter(is_version)
		.map_or(0, |s| s.parse().unwrap_or(0));
	Some((major, minor))
}

/// Loads o200k, the fallback vocabulary. The other vocabularies load on first use (about 15-25 ms
/// and 20-45 MB each), so only the ones a deployment's models need take memory.
pub fn preload_tokenizers() {
	let _ = o200k_base();
}

fn o200k_base() -> &'static CoreBpe {
	tiktoken::get_encoding("o200k_base").expect("o200k_base is enabled")
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn claude_versions() {
		for (model, want) in [
			("claude-opus-4-7", Some((4, 7))),
			("claude-sonnet-4-5-20250929", Some((4, 5))),
			("claude-opus-4-20250514", Some((4, 0))),
			("claude-opus-4@20250514", Some((4, 0))),
			("claude-3-7-sonnet-20250219", Some((3, 7))),
			("us.anthropic.claude-sonnet-5-5-v1:0", Some((5, 5))),
			("anthropic.claude-v2", Some((0, 0))),
			("gpt-5", None),
		] {
			assert_eq!(claude_version(model), want, "{model}");
		}
	}

	#[test]
	fn vocabulary_for_model() {
		for (model, want) in [
			("deepseek-v4-flash", "deepseek_v4"),
			("deepseek-chat", "deepseek_v4"),
			("deepseek-ai/DeepSeek-V3", "deepseek_v3"),
			("glm-5.3-flash", "glm5"),
			("glm-4.5", "glm4"),
			("kimi-k3", "kimi_k3"),
			("kimi-k2-0905-preview", "kimi_k2"),
			("qwen3.5-plus", "qwen3_5"),
			("qwen-plus", "qwen2"),
			("MiniMax-M2", "minimax_m2"),
			("openrouter/deepseek-v4-flash", "deepseek_v4"),
			("gpt-5", "o200k_base"),
			// Vocabularies that are not enabled, or not public, fall back to o200k.
			("gpt-4", "o200k_base"),
			("llama-4-maverick", "o200k_base"),
			("claude-sonnet-4-5", "o200k_base"),
			("doubao-seed-2.1-lite", "o200k_base"),
			("", "o200k_base"),
		] {
			let want = tiktoken::get_encoding(want).unwrap();
			assert!(
				std::ptr::eq(Vocabulary::for_model(model).bpe, want),
				"{model}"
			);
		}
	}

	/// Token counts of one Chinese sample as reported by each provider's API (`prompt_tokens` with
	/// the chat template subtracted). o200k counts 110 for all of them.
	#[test]
	fn chinese_matches_provider_counts() {
		let text = "哈哈哈真的假的？？我昨天也遇到了一模一样的情况！！先是外卖晚了四十分钟，然后打开一看汤全洒了😭😭 客服还一直说\"亲亲这边帮您反馈一下哦\"……反馈了个寂寞。算了算了，今天打算自己做饭，番茄炒蛋走起～你们有啥简单又好吃的菜推荐吗？最好十分钟能搞定的那种，懒人一枚🙋";
		for (model, want) in [
			("deepseek-v4-flash", 85),
			("glm-5.3-flash", 84),
			("kimi-k3", 78),
			("gpt-5", 110),
		] {
			assert_eq!(Vocabulary::for_model(model).count(text), want, "{model}");
		}
	}

	/// Qwen's and MiniMax's tokenizers compose characters first, so `e` + U+0301 counts as `é`.
	#[test]
	fn nfc_before_counting() {
		let decomposed = "e\u{301} a\u{308} n\u{303}";
		let composed = "é ä ñ";
		for model in ["qwen3.5-plus", "qwen-plus", "MiniMax-M2"] {
			let vocab = Vocabulary::for_model(model);
			assert_eq!(vocab.count(decomposed), vocab.count(composed), "{model}");
		}
	}
}
