use crate::{
    api::{ApiError, Result},
    tokenizer::Tokens,
};
use serde_json::{Map, Value, json};
use std::sync::Arc;

fn suffix_overlap(text: &str, tag: &str) -> usize {
    tag.char_indices()
        .map(|(i, _)| i)
        .filter(|&i| i > 0 && text.ends_with(&tag[..i]))
        .max()
        .unwrap_or(0)
}

pub struct StopText {
    stops: Vec<String>,
    pending: String,
    pub hit: bool,
}
impl StopText {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            pending: String::new(),
            hit: false,
        }
    }
    pub fn push(&mut self, text: &str, final_piece: bool) -> String {
        if self.hit {
            return String::new();
        }
        self.pending.push_str(text);
        if let Some(end) = self.stops.iter().filter_map(|s| self.pending.find(s)).min() {
            self.hit = true;
            self.pending.truncate(end);
            return std::mem::take(&mut self.pending);
        }
        let hold = if final_piece {
            0
        } else {
            self.stops
                .iter()
                .map(|s| suffix_overlap(&self.pending, s))
                .max()
                .unwrap_or(0)
        };
        let tail = self.pending.split_off(self.pending.len() - hold);
        std::mem::replace(&mut self.pending, tail)
    }
}

pub struct Detokenizer {
    tokens: Arc<Tokens>,
    pending: Vec<u32>,
    tail: String,
    pub thinking: bool,
    after_think: bool,
    pub reasoning: String,
}
impl Detokenizer {
    pub fn new(tokens: Arc<Tokens>, thinking: bool) -> Self {
        Self {
            tokens,
            thinking,
            pending: Vec::new(),
            tail: String::new(),
            after_think: false,
            reasoning: String::new(),
        }
    }
    pub fn decode(&mut self, token: u32) -> String {
        self.pending.push(token);
        let text = self.tokens.decode(&self.pending);
        if text.ends_with('\u{fffd}') {
            return String::new();
        }
        self.pending.clear();
        text
    }
    pub fn flush(&mut self) -> String {
        let text = self.tokens.decode(&self.pending);
        self.pending.clear();
        text
    }
    pub fn route(&mut self, text: &str, final_piece: bool) -> (String, String) {
        let (reasoning, content) = if self.thinking {
            self.tail.push_str(text);
            if let Some(at) = self.tail.find("</think>") {
                let reasoning = self.tail[..at].to_owned();
                let content = self.tail[at + 8..].trim_start_matches('\n').to_owned();
                self.tail.clear();
                self.thinking = false;
                self.after_think = content.is_empty();
                (reasoning, content)
            } else {
                let hold = if final_piece {
                    0
                } else {
                    suffix_overlap(&self.tail, "</think>")
                };
                let pending = self.tail.split_off(self.tail.len() - hold);
                (std::mem::replace(&mut self.tail, pending), String::new())
            }
        } else {
            let content = if self.after_think {
                text.trim_start_matches('\n')
            } else {
                text
            }
            .to_owned();
            if !content.is_empty() {
                self.after_think = false;
            }
            (String::new(), content)
        };
        self.reasoning.push_str(&reasoning);
        (reasoning, content)
    }
}

pub struct ToolText {
    tools: Vec<Value>,
    pending: String,
    active: Option<Value>,
    pub content: String,
    pub calls: Vec<Value>,
}

impl ToolText {
    pub fn new(tools: Vec<Value>) -> Self {
        Self {
            tools,
            pending: String::new(),
            active: None,
            content: String::new(),
            calls: Vec::new(),
        }
    }
    fn parse(&self, body: &str) -> Result<Value> {
        let invalid = || ApiError::model("Model emitted an invalid tool call");
        let (name, args) = if body.trim_start().starts_with('{') {
            let call: Value = serde_json::from_str(body).map_err(|_| invalid())?;
            let name = call["name"].as_str().ok_or_else(invalid)?.to_owned();
            let args = match &call["arguments"] {
                Value::String(s) => serde_json::from_str(s).map_err(|_| invalid())?,
                value => value.clone(),
            };
            (name, args)
        } else {
            let body = body
                .trim()
                .strip_prefix("<function=")
                .and_then(|b| b.strip_suffix("</function>"))
                .ok_or_else(invalid)?;
            let (name, mut params) = body.split_once('>').ok_or_else(invalid)?;
            let schema = self
                .tools
                .iter()
                .find(|t| t["function"]["name"] == name)
                .map(|t| &t["function"]["parameters"]["properties"]);
            let mut args = Map::new();
            while !params.trim().is_empty() {
                let (key, rest) = params
                    .trim_start()
                    .strip_prefix("<parameter=")
                    .and_then(|s| s.split_once('>'))
                    .ok_or_else(invalid)?;
                let end = rest
                    .match_indices("</parameter>")
                    .find(|(at, tag)| {
                        let tail = rest[at + tag.len()..].trim_start();
                        tail.is_empty() || tail.starts_with("<parameter=")
                    })
                    .map(|(at, _)| at)
                    .ok_or_else(invalid)?;
                let raw = rest[..end].strip_prefix('\n').unwrap_or(&rest[..end]);
                let raw = raw.strip_suffix('\n').unwrap_or(raw);
                let value = parameter_value(schema.map(|s| &s[key]).unwrap_or(&Value::Null), raw)
                    .map_err(|_| {
                    ApiError::model(format!("Invalid JSON for tool parameter {key}"))
                })?;
                args.insert(key.into(), value);
                params = &rest[end + "</parameter>".len()..];
            }
            (name.to_owned(), Value::Object(args))
        };
        if !self.tools.iter().any(|t| t["function"]["name"] == name) {
            return Err(ApiError::model(format!("Model emitted an unknown tool: {name}")));
        }
        if !args.is_object() {
            return Err(ApiError::model(format!("Model emitted invalid arguments for {name}")));
        }
        Ok(json!({"type":"function",
                  "function":{"name":name,"arguments":args.to_string()}}))
    }

    // a failed call's raw text to local/flashbang/engine.log
    pub fn log(&self, error: ApiError) -> ApiError {
        crate::note(&format!("tool call failed: {}\n{}\n(end of tool call)", error.message, self.pending));
        error
    }

    pub fn push(&mut self, text: &str, final_piece: bool) -> Result<(String, Vec<Value>)> {
        const START: &str = "<tool_call>";
        const END: &str = "</tool_call>";
        self.pending.push_str(text);
        let mut content = String::new();
        let mut calls = Vec::new();
        while !self.pending.is_empty() {
            let start = if self.tools.is_empty() {
                None
            } else {
                self.pending.find(START)
            };
            let Some(start) = start else {
                let hold = if final_piece || self.tools.is_empty() {
                    0
                } else {
                    suffix_overlap(&self.pending, START)
                };
                let tail = self.pending.split_off(self.pending.len() - hold);
                content.push_str(&std::mem::replace(&mut self.pending, tail));
                break;
            };
            content.push_str(&self.pending[..start]);
            self.pending.drain(..start);
            let end = self
                .pending
                .match_indices(END)
                .find(|(at, _)| {
                    let body = &self.pending[START.len()..*at];
                    if body.trim_start().starts_with('{') {
                        serde_json::from_str::<Value>(body).is_ok()
                    } else {
                        body.trim_end().ends_with("</function>")
                    }
                })
                .map(|(at, _)| at);
            let Some(end) = end else {
                // an unknown tool is not streamed: it fails once complete, so its whole text reaches the log
                if let Some((name, args)) = self.preview(&self.pending[START.len()..])
                    .filter(|(name, _)| self.tools.iter().any(|t| t["function"]["name"] == *name))
                {
                    calls.extend(self.emit(&name, &args)?);
                }
                if final_piece {
                    return Err(ApiError::model("Model emitted an incomplete tool call"));
                }
                break;
            };
            let body = &self.pending[START.len()..end];
            let call = self.parse(body)?;
            let args = json_arguments(body)
                .map(|(_, args)| args.to_owned())
                .unwrap_or_else(|| call["function"]["arguments"].as_str().unwrap().to_owned());
            if serde_json::from_str::<Value>(&args)
                .map(|v| v.to_string())
                .ok()
                .as_deref()
                != call["function"]["arguments"].as_str()
            {
                return Err(ApiError::model("Model emitted inconsistent tool arguments"));
            }
            calls.extend(self.emit(call["function"]["name"].as_str().unwrap(), &args)?);
            self.calls.push(self.active.take().unwrap());
            self.pending.drain(..end + END.len());
        }
        self.content.push_str(&content);
        Ok((content, calls))
    }

    pub fn finish(&mut self, text: &str, truncated: bool) -> Result<(String, Vec<Value>)> {
        if !truncated {
            return self.push(text, true);
        }
        let result = self.push(text, false)?;
        if !self.pending.starts_with("<tool_call>") {
            let (tail, calls) = self.push("", true)?;
            return Ok((result.0 + &tail, [result.1, calls].concat()));
        }
        if let Some(call) = self.active.take() {
            self.calls.push(call);
        }
        // An output limit can leave arguments unfinished; the API reports finish_reason=length.
        self.pending.clear();
        Ok(result)
    }

    fn emit(&mut self, name: &str, args: &str) -> Result<Option<Value>> {
        if !self.tools.iter().any(|t| t["function"]["name"] == name) {
            return Err(ApiError::model(format!("Model emitted an unknown tool: {name}")));
        }
        let index = self.calls.len();
        if let Some(call) = &mut self.active {
            let old = call["function"]["arguments"].as_str().unwrap();
            let tail = args
                .strip_prefix(old)
                .filter(|_| call["function"]["name"] == name)
                .ok_or_else(|| ApiError::model("Model emitted inconsistent tool arguments"))?;
            if tail.is_empty() {
                return Ok(None);
            }
            let delta = json!({"index":index,"function":{"arguments":tail}});
            call["function"]["arguments"] = json!(args);
            Ok(Some(delta))
        } else {
            let call = json!({"id":format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]),
                "type":"function","function":{"name":name,"arguments":args}});
            self.active = Some(call.clone());
            let mut delta = call;
            delta["index"] = json!(index);
            Ok(Some(delta))
        }
    }

    fn preview(&self, body: &str) -> Option<(String, String)> {
        if let Some((name, args)) = json_arguments(body) {
            return Some((name, args.to_owned()));
        }
        let (name, mut params) = body
            .trim_start()
            .strip_prefix("<function=")?
            .split_once('>')?;
        let schema = self
            .tools
            .iter()
            .find(|t| t["function"]["name"] == name)
            .map(|t| &t["function"]["parameters"]["properties"]);
        let mut args = "{".to_owned();
        let mut count = 0;
        loop {
            let Some((key, rest)) = params
                .trim_start()
                .strip_prefix("<parameter=")
                .and_then(|s| s.split_once('>'))
            else {
                break;
            };
            let end = rest
                .match_indices("</parameter>")
                .find(|(at, tag)| {
                    let tail = rest[at + tag.len()..].trim_start();
                    tail.starts_with("<parameter=") || tail.starts_with("</function>")
                })
                .map(|(at, _)| at);
            let spec = schema.map(|s| &s[key]).unwrap_or(&Value::Null);
            let value = if let Some(end) = end {
                let raw = rest[..end].strip_prefix('\n').unwrap_or(&rest[..end]);
                let raw = raw.strip_suffix('\n').unwrap_or(raw);
                parameter_value(spec, raw).ok()?.to_string()
            } else if string_parameter(spec) {
                // Hold a possible closing tag and its surrounding whitespace until it is unambiguous.
                let end = rest
                    .find("</parameter>")
                    .unwrap_or(rest.len() - suffix_overlap(rest, "</parameter>"));
                let raw = rest[..end]
                    .strip_prefix('\n')
                    .unwrap_or(&rest[..end])
                    .trim_end_matches(['\n', '\r', ' ', '\t']);
                let mut value = json!(raw).to_string();
                value.pop();
                value
            } else {
                break;
            };
            if count > 0 {
                args.push(',');
            }
            args.push_str(&json!(key).to_string());
            args.push(':');
            args.push_str(&value);
            count += 1;
            let Some(end) = end else {
                break;
            };
            params = &rest[end + "</parameter>".len()..];
        }
        Some((name.to_owned(), args))
    }
}

fn string_parameter(schema: &Value) -> bool {
    schema["type"] == "string"
        || (schema.get("type").is_none()
            && schema.get("anyOf").is_none()
            && schema.get("oneOf").is_none())
}

fn parameter_value(schema: &Value, raw: &str) -> std::result::Result<Value, serde_json::Error> {
    if string_parameter(schema) {
        return Ok(json!(raw));
    }
    serde_json::from_str(raw).or_else(|error| {
        let string = schema["type"]
            .as_array()
            .is_some_and(|v| v.iter().any(|t| t == "string"))
            || ["anyOf", "oneOf"].iter().any(|k| {
                schema[*k]
                    .as_array()
                    .is_some_and(|v| v.iter().any(|s| s["type"] == "string"))
            });
        if string { Ok(json!(raw)) } else { Err(error) }
    })
}

fn json_arguments(body: &str) -> Option<(String, &str)> {
    let mut rest = body.trim_start().strip_prefix('{')?.trim_start();
    let mut name = None;
    loop {
        let mut key = serde_json::Deserializer::from_str(rest).into_iter::<String>();
        let key_value = key.next()?.ok()?;
        rest = rest[key.byte_offset()..]
            .trim_start()
            .strip_prefix(':')?
            .trim_start();
        if key_value == "arguments" && rest.starts_with('{') && name.is_some() {
            let mut value = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
            return match value.next()? {
                Ok(_) => Some((name?, &rest[..value.byte_offset()])),
                Err(e) if e.is_eof() => Some((name?, rest)),
                Err(_) => None,
            };
        }
        let mut value = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        let parsed = value.next()?.ok()?;
        if key_value == "name" {
            name = parsed.as_str().map(str::to_owned);
        }
        rest = rest[value.byte_offset()..]
            .trim_start()
            .strip_prefix(',')?
            .trim_start();
    }
}
