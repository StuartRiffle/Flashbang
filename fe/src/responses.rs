use crate::api::{ApiError, Result};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde_json::{Map, Value, json};

// /v1/responses over the chat path: a request becomes a chat request, and chat's chunks and completion become the
// response's items and events. Nothing is stored (store: false): a request carries its whole conversation.

// what chat reads, named as Responses names it: sampling and llama.cpp's extensions
const PASSED: &[&str] = &[
    "temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty", "repetition_penalty",
    "repeat_last_n", "logit_bias", "min_tokens", "stop", "stop_token_ids", "ignore_eos", "top_logprobs",
    "reasoning_budget_tokens", "thinking_budget_tokens", "chat_template_kwargs", "enable_thinking", "parallel_tool_calls",
];
// a reasoning item's encrypted_content: its text, base64 after this mark (nothing here is secret)
const SEALED: &str = "fb1:";

pub fn to_chat(req: &Value) -> Result<Value> {
    for key in ["previous_response_id", "conversation", "prompt"] {
        if req.get(key).is_some_and(|v| !v.is_null()) {
            return Err(ApiError::bad(
                format!("{key} is not supported: nothing is stored, so send the whole conversation as input"),
                key,
            ));
        }
    }
    if req["background"] == true {
        return Err(ApiError::bad("Background responses are not supported", "background"));
    }
    let mut chat = Map::new();
    for key in PASSED {
        if let Some(value) = req.get(*key) {
            chat.insert(key.to_string(), value.clone());
        }
    }
    if let Some(value) = req.get("max_output_tokens") {
        chat.insert("max_tokens".into(), value.clone());
    }
    match req.get("reasoning").filter(|v| !v.is_null()) {
        Some(Value::Object(reasoning)) => {
            if let Some(effort) = reasoning.get("effort") {
                chat.insert("reasoning_effort".into(), effort.clone());
            }
        }
        Some(_) => return Err(ApiError::bad("reasoning must be an object", "reasoning")),
        None => {}
    }
    if let Some(format) = req["text"].get("format") {
        chat.insert("response_format".into(), format.clone());
    }
    if let Some(tools) = req.get("tools").filter(|v| !v.is_null()) {
        let tools = tools.as_array().ok_or_else(|| ApiError::bad("tools must be a list", "tools"))?;
        let tools = tools
            .iter()
            .map(|tool| match tool.as_object() {
                Some(function) if tool["type"] == "function" => {
                    let mut function = function.clone();
                    function.remove("type");
                    Ok(json!({"type":"function","function":function}))
                }
                _ => Err(ApiError::bad(format!("Unsupported tool type {}: only function tools", tool["type"]), "tools")),
            })
            .collect::<Result<Vec<_>>>()?;
        chat.insert("tools".into(), json!(tools));
    }
    if let Some(choice) = req.get("tool_choice").filter(|v| !v.is_null()) {
        let choice = match choice {
            Value::String(_) => choice.clone(),
            _ if choice["type"] == "function" && choice["name"].is_string() => {
                json!({"type":"function","function":{"name":choice["name"]}})
            }
            _ => {
                return Err(ApiError::bad(
                    "Unsupported tool_choice: auto, none, required or a function",
                    "tool_choice",
                ));
            }
        };
        chat.insert("tool_choice".into(), choice);
    }
    let mut messages = Vec::new();
    match req.get("instructions").filter(|v| !v.is_null()) {
        Some(Value::String(text)) => messages.push(json!({"role":"system","content":text})),
        Some(_) => return Err(ApiError::bad("instructions must be a string", "instructions")),
        None => {}
    }
    match &req["input"] {
        Value::String(text) => messages.push(json!({"role":"user","content":text})),
        Value::Array(items) if !items.is_empty() => input(items, &mut messages)?,
        _ => return Err(ApiError::bad("input must be a string or a nonempty list of items", "input")),
    }
    chat.insert("messages".into(), json!(messages));
    Ok(Value::Object(chat))
}

// input items as chat messages: reasoning, assistant text and function calls in a row are one assistant turn, its
// reasoning, content and calls each joined, as chat's reply has them
fn input(items: &[Value], messages: &mut Vec<Value>) -> Result<()> {
    let mut turn: Option<Value> = None;
    for item in items {
        let kind = item["type"].as_str().unwrap_or("message"); // an easy input message has no type
        if matches!(kind, "reasoning" | "function_call") || (kind == "message" && item["role"] == "assistant") {
            let turn = turn.get_or_insert_with(|| json!({"role":"assistant","content":""}));
            match kind {
                "reasoning" => append(turn, "reasoning_content", &reasoning_text(item)),
                "function_call" => {
                    if !turn["tool_calls"].is_array() {
                        turn["tool_calls"] = json!([]);
                    }
                    turn["tool_calls"].as_array_mut().unwrap().push(json!({"id":item["call_id"],"type":"function",
                        "function":{"name":item["name"],"arguments":item["arguments"]}}));
                }
                _ => match content(&item["content"])? {
                    Value::String(text) => append(turn, "content", &text),
                    _ => return Err(ApiError::bad("Assistant content must be text", "input")),
                },
            }
            continue;
        }
        messages.extend(turn.take());
        match kind {
            "message" => messages.push(json!({"role":item["role"],"content":content(&item["content"])?})),
            "function_call_output" => messages.push(json!({"role":"tool","tool_call_id":item["call_id"],
                "content":content(&item["output"])?})),
            _ => return Err(ApiError::bad(format!("Unsupported input item type {kind}"), "input")),
        }
    }
    messages.extend(turn);
    Ok(())
}

fn append(turn: &mut Value, key: &str, text: &str) {
    if !text.is_empty() {
        turn[key] = json!(format!("{}{text}", turn[key].as_str().unwrap_or("")));
    }
}

// content as chat's: text alone is a string, with images a list of text and image_url parts
fn content(value: &Value) -> Result<Value> {
    let Some(parts) = value.as_array() else {
        return value.as_str().map(|s| json!(s)).ok_or_else(|| ApiError::bad("Invalid message content", "input"));
    };
    let parts = parts
        .iter()
        .map(|part| match part["type"].as_str() {
            Some("input_text" | "output_text") => Ok(json!({"type":"text","text":part["text"]})),
            Some("refusal") => Ok(json!({"type":"text","text":part["refusal"]})),
            Some("input_image") if part["image_url"].is_string() => {
                Ok(json!({"type":"image_url","image_url":{"url":part["image_url"]}}))
            }
            _ => Err(ApiError::bad(format!("Unsupported content part {}", part["type"]), "input")),
        })
        .collect::<Result<Vec<_>>>()?;
    if parts.iter().all(|p| p["type"] == "text") {
        return Ok(json!(parts.iter().filter_map(|p| p["text"].as_str()).collect::<String>()));
    }
    Ok(json!(parts))
}

// a reasoning item's text: its reasoning_text parts, else what this server sealed in encrypted_content, else its summary
fn reasoning_text(item: &Value) -> String {
    let join = |key: &str| item[key].as_array().into_iter().flatten().filter_map(|p| p["text"].as_str()).collect::<String>();
    let text = join("content");
    if !text.is_empty() {
        return text;
    }
    item["encrypted_content"]
        .as_str()
        .and_then(|s| s.strip_prefix(SEALED))
        .and_then(|s| BASE64.decode(s).ok())
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .unwrap_or_else(|| join("summary"))
}

// chat's parameter names in an error, as the request named them
pub fn rename(mut error: ApiError) -> ApiError {
    error.param = error.param.map(|p| {
        match p.as_str() {
            "messages" => "input",
            "max_tokens" | "max_completion_tokens" => "max_output_tokens",
            "reasoning_effort" => "reasoning.effort",
            "response_format" => "text.format",
            p => p,
        }
        .to_owned()
    });
    error
}

fn id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

// chat's output as a response: its output items in the order the model wrote them (a new item when the kind of text
// changes or another call starts), and the stream's events
pub struct Encoder {
    pub response: Value,
    pub events: Vec<Value>, // not sent yet
    sequence: u64,
    open: bool,        // the last output item is still streaming
    call: Option<u64>, // its chat tool-call index, when it is a function call
    seal: bool,        // reasoning items carry encrypted_content
}

impl Encoder {
    pub fn new(req: &Value) -> Self {
        let echo = |key: &str, default: Value| req.get(key).filter(|v| !v.is_null()).cloned().unwrap_or(default);
        let response = json!({
            "id": id("resp"),
            "object": "response",
            "created_at": crate::unix_nanos() / 1_000_000_000,
            "status": "in_progress",
            "model": "",
            "output": [],
            "usage": null,
            "error": null,
            "incomplete_details": null,
            "instructions": echo("instructions", Value::Null),
            "max_output_tokens": echo("max_output_tokens", Value::Null),
            "parallel_tool_calls": echo("parallel_tool_calls", json!(true)),
            "previous_response_id": null,
            "reasoning": echo("reasoning", json!({"effort":null,"summary":null})),
            "store": false,
            "temperature": echo("temperature", json!(1.0)),
            "text": echo("text", json!({"format":{"type":"text"}})),
            "tool_choice": echo("tool_choice", json!("auto")),
            "tools": echo("tools", json!([])),
            "top_p": echo("top_p", json!(0.95)),
            "truncation": "disabled",
            "metadata": echo("metadata", json!({})),
        });
        let seal = req["include"].as_array().is_some_and(|v| v.iter().any(|i| i == "reasoning.encrypted_content"));
        Self {
            response,
            events: Vec::new(),
            sequence: 0,
            open: false,
            call: None,
            seal,
        }
    }

    // a value of chat's output: a chunk's delta, or the completion that ends it
    pub fn push(&mut self, value: &Value) {
        if self.sequence == 0 {
            self.response["model"] = value["model"].clone();
            self.emit("response.created", json!({"response":self.response}));
            self.emit("response.in_progress", json!({"response":self.response}));
        }
        let choice = &value["choices"][0];
        if value["object"] == "chat.completion" {
            return self.finish(choice["finish_reason"].as_str().unwrap_or("stop"), &value["usage"]);
        }
        let delta = &choice["delta"];
        if let Some(text) = delta["reasoning_content"].as_str() {
            self.text("reasoning", text);
        }
        if let Some(text) = delta["content"].as_str() {
            self.text("message", text);
        }
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            self.function_call(call);
        }
    }

    pub fn fail(&mut self, error: &ApiError) {
        self.response["status"] = json!("failed");
        self.response["error"] = json!({"code":"server_error","message":error.message});
        self.emit("response.failed", json!({"response":self.response}));
    }

    fn finish(&mut self, reason: &str, usage: &Value) {
        self.close();
        let incomplete = reason == "length";
        let response = &mut self.response;
        response["status"] = json!(if incomplete { "incomplete" } else { "completed" });
        if incomplete {
            response["incomplete_details"] = json!({"reason":"max_output_tokens"});
        }
        response["usage"] = json!({
            "input_tokens": usage["prompt_tokens"],
            "input_tokens_details": {"cached_tokens":0},
            "output_tokens": usage["completion_tokens"],
            "output_tokens_details": {"reasoning_tokens":usage["completion_tokens_details"]["reasoning_tokens"]},
            "total_tokens": usage["total_tokens"],
        });
        let kind = if incomplete { "response.incomplete" } else { "response.completed" };
        self.emit(kind, json!({"response":self.response}));
    }

    fn text(&mut self, kind: &str, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if !self.open || self.last()["type"] != kind {
            self.close();
            let (item, part) = if kind == "reasoning" {
                (json!({"id":id("rs"),"type":"reasoning","summary":[],"content":[]}),
                 json!({"type":"reasoning_text","text":""}))
            } else {
                (json!({"id":id("msg"),"type":"message","status":"in_progress","role":"assistant","content":[]}),
                 json!({"type":"output_text","text":"","annotations":[],"logprobs":[]}))
            };
            self.add(item);
            self.last_mut()["content"].as_array_mut().unwrap().push(part.clone());
            let (index, id) = self.at();
            self.emit("response.content_part.added", json!({"item_id":id,"output_index":index,"content_index":0,"part":part}));
        }
        if let Value::String(text) = &mut self.last_mut()["content"][0]["text"] {
            text.push_str(delta);
        }
        let (index, id) = self.at();
        let mut event = json!({"item_id":id,"output_index":index,"content_index":0,"delta":delta});
        if kind == "reasoning" {
            self.emit("response.reasoning_text.delta", event);
        } else {
            event["logprobs"] = json!([]);
            self.emit("response.output_text.delta", event);
        }
    }

    // a chat tool-call delta: the first of a call has its id and name
    fn function_call(&mut self, delta: &Value) {
        let index = delta["index"].as_u64();
        if !self.open || self.call != index {
            self.close();
            self.add(json!({"id":id("fc"),"type":"function_call","status":"in_progress","call_id":delta["id"],
                "name":delta["function"]["name"],"arguments":""}));
            self.call = index;
        }
        let Some(args) = delta["function"]["arguments"].as_str().filter(|a| !a.is_empty()) else {
            return;
        };
        if let Value::String(text) = &mut self.last_mut()["arguments"] {
            text.push_str(args);
        }
        let (index, id) = self.at();
        self.emit("response.function_call_arguments.delta", json!({"item_id":id,"output_index":index,"delta":args}));
    }

    fn add(&mut self, item: Value) {
        self.response["output"].as_array_mut().unwrap().push(item.clone());
        self.open = true;
        let (index, _) = self.at();
        self.emit("response.output_item.added", json!({"output_index":index,"item":item}));
    }

    fn close(&mut self) {
        if !std::mem::take(&mut self.open) {
            return;
        }
        self.call = None;
        let (index, id) = self.at();
        let seal = self.seal;
        let item = self.last_mut();
        let mut events = Vec::new();
        match item["type"].as_str().unwrap() {
            "function_call" => {
                item["status"] = json!("completed");
                events.push(("response.function_call_arguments.done",
                    json!({"item_id":id,"output_index":index,"name":item["name"],"arguments":item["arguments"]})));
            }
            kind => {
                let part = item["content"][0].clone();
                let mut done = json!({"item_id":id,"output_index":index,"content_index":0,"text":part["text"]});
                if kind == "message" {
                    item["status"] = json!("completed");
                    done["logprobs"] = json!([]);
                    events.push(("response.output_text.done", done));
                } else {
                    if seal {
                        item["encrypted_content"] = json!(format!("{SEALED}{}", BASE64.encode(part["text"].as_str().unwrap())));
                    }
                    events.push(("response.reasoning_text.done", done));
                }
                events.push(("response.content_part.done",
                    json!({"item_id":id,"output_index":index,"content_index":0,"part":part})));
            }
        }
        events.push(("response.output_item.done", json!({"output_index":index,"item":item.clone()})));
        for (kind, event) in events {
            self.emit(kind, event);
        }
    }

    fn emit(&mut self, kind: &str, fields: Value) {
        let mut event = json!({"type":kind,"sequence_number":self.sequence});
        if let Value::Object(fields) = fields {
            event.as_object_mut().unwrap().extend(fields);
        }
        self.sequence += 1;
        self.events.push(event);
    }

    fn last(&self) -> &Value {
        self.response["output"].as_array().unwrap().last().unwrap()
    }
    fn last_mut(&mut self) -> &mut Value {
        self.response["output"].as_array_mut().unwrap().last_mut().unwrap()
    }
    // the last item's output index and id
    fn at(&self) -> (usize, Value) {
        (self.response["output"].as_array().unwrap().len() - 1, self.last()["id"].clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{api, vision::Kind};

    fn chunk(delta: Value) -> Value {
        json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"M",
            "choices":[{"index":0,"delta":delta,"finish_reason":null}]})
    }
    fn completion(finish: &str) -> Value {
        json!({"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"M",
            "choices":[{"index":0,"message":{},"finish_reason":finish}],
            "usage":{"prompt_tokens":10,"completion_tokens":7,"total_tokens":17,"completion_tokens_details":{"reasoning_tokens":2}}})
    }

    #[test]
    fn requests_as_chat() {
        let req = json!({"model":"x","instructions":"Be brief.","max_output_tokens":64,"reasoning":{"effort":"none"},
            "temperature":0.2,"top_k":5,"store":false,"include":["reasoning.encrypted_content"],"prompt_cache_key":"k",
            "text":{"format":{"type":"text"}},"tool_choice":{"type":"function","name":"f"},
            "tools":[{"type":"function","name":"f","description":"F.","parameters":{"type":"object","properties":{}},"strict":false}],
            "input":[
                {"role":"developer","content":"Use tools."},
                {"type":"message","role":"user","content":[{"type":"input_text","text":"Look "},{"type":"input_text","text":"here."}]},
                {"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"Hm."}]},
                {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Calling."}]},
                {"type":"function_call","call_id":"call_1","name":"f","arguments":"{\"a\":1}"},
                {"type":"function_call","call_id":"call_2","name":"f","arguments":"{}"},
                {"type":"function_call_output","call_id":"call_1","output":"one"},
                {"type":"function_call_output","call_id":"call_2","output":[{"type":"input_text","text":"two"}]},
                {"role":"user","content":[{"type":"input_text","text":"And this?"},{"type":"input_image","image_url":"data:image/png;base64,AA=="}]}
            ]});
        let chat = to_chat(&req).unwrap();
        assert_eq!(chat["max_tokens"], 64);
        assert_eq!(chat["reasoning_effort"], "none");
        assert_eq!((chat["temperature"].clone(), chat["top_k"].clone()), (json!(0.2), json!(5)));
        assert_eq!(chat["response_format"], json!({"type":"text"}));
        assert_eq!(chat["tool_choice"], json!({"type":"function","function":{"name":"f"}}));
        assert_eq!(chat["tools"][0], json!({"type":"function","function":{"name":"f","description":"F.",
            "parameters":{"type":"object","properties":{}},"strict":false}}));
        assert!(chat.get("store").is_none() && chat.get("include").is_none() && chat.get("prompt_cache_key").is_none());
        assert_eq!(chat["messages"], json!([
            {"role":"system","content":"Be brief."},
            {"role":"developer","content":"Use tools."},
            {"role":"user","content":"Look here."},
            {"role":"assistant","content":"Calling.","reasoning_content":"Hm.","tool_calls":[
                {"id":"call_1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}},
                {"id":"call_2","type":"function","function":{"name":"f","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"call_1","content":"one"},
            {"role":"tool","tool_call_id":"call_2","content":"two"},
            {"role":"user","content":[{"type":"text","text":"And this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}
        ]));
        // chat takes it: instructions and developer messages become one system message, arguments objects
        let options = api::chat_options(&chat, Kind::Qwen).unwrap();
        assert_eq!(options.messages[0], json!({"role":"system","content":"You must call f to answer this request.\n\nBe brief.\n\nUse tools."}));
        assert_eq!(options.messages[2]["tool_calls"][0]["function"]["arguments"], json!({"a":1}));
        assert_eq!(to_chat(&json!({"input":"Hi."})).unwrap()["messages"], json!([{"role":"user","content":"Hi."}]));

        let refused = |req: Value| to_chat(&req).unwrap_err().param;
        assert_eq!(refused(json!({"input":"Hi.","previous_response_id":"resp_1"})).as_deref(), Some("previous_response_id"));
        assert_eq!(refused(json!({"input":"Hi.","tools":[{"type":"web_search"}]})).as_deref(), Some("tools"));
        assert_eq!(refused(json!({"input":"Hi.","tool_choice":{"type":"allowed_tools"}})).as_deref(), Some("tool_choice"));
        assert_eq!(refused(json!({"input":[{"type":"item_reference","id":"x"}]})).as_deref(), Some("input"));
        assert_eq!(refused(json!({"input":[]})).as_deref(), Some("input"));
        assert_eq!(rename(api::limits(&json!({"max_tokens":0}), 1, 8, 8).unwrap_err()).param.as_deref(), Some("max_output_tokens"));
    }

    #[test]
    fn chat_output_as_items_and_events() {
        let mut encoder = Encoder::new(&json!({"input":"Hi.","include":["reasoning.encrypted_content"]}));
        let deltas = [
            json!({"role":"assistant","content":""}),
            json!({"reasoning_content":"Think"}),
            json!({"reasoning_content":"ing.","content":"Hi"}),
            json!({"content":" there"}),
            json!({"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}]}),
            json!({"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}),
            json!({"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"g","arguments":"{}"}}]}),
        ];
        for delta in deltas {
            encoder.push(&chunk(delta));
        }
        encoder.push(&completion("tool_calls"));
        let kinds = encoder.events.iter().map(|e| e["type"].as_str().unwrap().strip_prefix("response.").unwrap()).collect::<Vec<_>>();
        assert_eq!(kinds, [
            "created", "in_progress",
            "output_item.added", "content_part.added", "reasoning_text.delta", "reasoning_text.delta",
            "reasoning_text.done", "content_part.done", "output_item.done",
            "output_item.added", "content_part.added", "output_text.delta", "output_text.delta",
            "output_text.done", "content_part.done", "output_item.done",
            "output_item.added", "function_call_arguments.delta", "function_call_arguments.delta",
            "function_call_arguments.done", "output_item.done",
            "output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done",
            "completed",
        ]);
        assert!(encoder.events.iter().enumerate().all(|(i, e)| e["sequence_number"] == i));
        let response = &encoder.response;
        assert_eq!((response["status"].as_str(), response["model"].as_str()), (Some("completed"), Some("M")));
        assert_eq!(response["usage"]["output_tokens_details"]["reasoning_tokens"], 2);
        assert_eq!(encoder.events.last().unwrap()["response"], *response);
        let output = response["output"].as_array().unwrap();
        assert_eq!(output.iter().map(|i| i["type"].as_str().unwrap()).collect::<Vec<_>>(),
            ["reasoning", "message", "function_call", "function_call"]);
        assert_eq!(output[0]["content"][0]["text"], "Thinking.");
        assert_eq!(output[1]["content"][0]["text"], "Hi there");
        assert_eq!((output[2]["call_id"].as_str(), output[2]["arguments"].as_str()), (Some("call_a"), Some("{\"x\":1}")));
        assert_eq!(output[3]["name"], "g");
        assert!(output.iter().all(|i| i["status"].is_null() || i["status"] == "completed"));

        // sent back as the next request's input, the reply is chat's assistant message again (sealed reasoning too)
        let mut items = output.clone();
        items[0]["content"] = json!([]);
        items.push(json!({"type":"function_call_output","call_id":"call_a","output":"ok"}));
        let chat = to_chat(&json!({"input":items})).unwrap();
        assert_eq!(chat["messages"][0], json!({"role":"assistant","content":"Hi there","reasoning_content":"Thinking.",
            "tool_calls":[{"id":"call_a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}},
                          {"id":"call_b","type":"function","function":{"name":"g","arguments":"{}"}}]}));
    }

    #[test]
    fn incomplete_and_failed() {
        let mut encoder = Encoder::new(&json!({"input":"Hi.","max_output_tokens":7}));
        encoder.push(&chunk(json!({"content":"Hel"})));
        encoder.push(&completion("length"));
        let last = encoder.events.last().unwrap();
        assert_eq!(last["type"], "response.incomplete");
        assert_eq!(last["response"]["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(last["response"]["max_output_tokens"], 7);
        assert!(last["response"]["output"][0].get("encrypted_content").is_none());

        let mut encoder = Encoder::new(&json!({"input":"Hi."}));
        encoder.push(&chunk(json!({"content":"Hel"})));
        encoder.fail(&ApiError::model("Model emitted an invalid tool call"));
        let last = encoder.events.last().unwrap();
        assert_eq!((last["type"].as_str(), last["response"]["status"].as_str()), (Some("response.failed"), Some("failed")));
        assert_eq!(last["response"]["error"]["message"], "Model emitted an invalid tool call");
    }
}
