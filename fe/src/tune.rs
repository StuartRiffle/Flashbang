// Trials: other settings (and other packages) for the engine, taken back unless someone keeps them. A trial's settings go
// to the engine as arguments, which it does not save, so whatever ends it (the engine's exit, a hang, no answer in time,
// the app's own end) leaves flashbang.yaml as it was. One task (drive) runs a trial from start to end; requests for text
// and images that come while the engine changes wait for it (gate). The agent that tunes may be the loaded model itself.
use crate::{
    App,
    api::{ApiError, Result, Sampling},
    backend::{Submit, Token},
    engine::{self, Change, Pair, Run, Values},
    http::{JsonBody, applied, body, plain},
    ipc,
};
use axum::{
    Json,
    body::{Body, to_bytes},
    extract::{Query, Request, State},
    http::{StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::time::sleep;

// the settings a trial may set
const TUNABLE: [&str; 26] = [
    "gpus", "head_gpu", "split", "vram_limit_mib", "reserve_mib", "expert_mib", "context", "slots", "kv_pages", "expert_dram_mib",
    "ngram_dram_mib", "kv_dram_mib", "expert_preload_all", "waves", "step_tokens", "mtp", "dflash", "mtp_streams", "mtp_depth",
    "mtp_chain_streams", "copy_drafts", "vision", "vision_q8", "vision_gpu", "vision_max_tokens", "image_gpu",
];
// those that change what the model writes: only with allow_output_changes
const OUTPUT: [&str; 4] = ["kv_format", "state_format", "residual_format", "tail_skip"];

const TICK: Duration = Duration::from_millis(250);
const DRAIN: Duration = Duration::from_secs(60); // replies on the way get this long to finish
// in ticks, which a PC that sleeps does not count
const STALL: u32 = 300 * 4; // a start without any progress is hung
const SILENCE: u32 = 120 * 4; // and so is an engine without stats
const PROBE: Duration = Duration::from_secs(180); // the test reply's
const RECENT: Duration = Duration::from_secs(600); // the conversations a context must hold
const ROOM: usize = 4096; // what they may grow by

pub fn tunable(key: &str) -> bool {
    TUNABLE.contains(&key) || OUTPUT.contains(&key)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Stage {
    Draining, // waits for the replies on the way
    Starting,
    Open, // it runs, until it is kept, taken back or its lease ends
    Keeping, // its settings go to the file
    Reverting,
    Kept,
    Reverted,
    Refused,    // it never started
    Superseded, // someone changed what runs by hand
}

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Stage::Draining => "draining",
            Stage::Starting => "starting",
            Stage::Open => "open",
            Stage::Keeping => "keeping",
            Stage::Reverting => "reverting",
            Stage::Kept => "kept",
            Stage::Reverted => "reverted",
            Stage::Refused => "refused",
            Stage::Superseded => "superseded",
        }
    }
    fn moving(self) -> bool {
        matches!(self, Stage::Draining | Stage::Starting | Stage::Keeping | Stage::Reverting)
    }
    fn over(self) -> bool {
        !self.moving() && self != Stage::Open
    }
}

// what ran before a trial, to go back to
#[derive(Clone, Default)]
struct Base {
    run: Run,
    running: bool,
    error: String,       // why it had stopped, if it had
    ctx: usize,          // its context
    file: Option<Value>, // the file's settings for the trial's packages
}

#[derive(Clone)]
struct Trial {
    id: u64,
    run: Run,
    set: Values, // the settings asked for
    why: String,
    interrupt: bool,     // cut off replies that take longer than DRAIN
    short_context: bool, // a context too small for the conversations of late is fine
    lease: Duration,
    until: Instant,
    stage: Stage,
    base: Base,
    failure: Value,        // where it failed and why
    restored: &'static str, // what runs after a revert: previous, known-good, safe, stopped or nothing
    load_s: f64,
    undo: bool, // it was kept, and is now taken back
    crash: bool, // no trial: the engine crashed and is started again
}

impl Trial {
    fn json(&self) -> Value {
        let left = (self.stage == Stage::Open).then(|| self.until.saturating_duration_since(Instant::now()).as_secs());
        // (small models take an open trial for a saved one)
        let next = match self.stage {
            Stage::Open => "Not saved yet: POST /tune/keep saves it, else it is taken back when lease_left (seconds) runs out",
            s if s.moving() => "GET /tune/trial?wait=100 waits for the outcome",
            _ => "",
        };
        json!({"id":self.id, "state":self.stage.name(), "next":next, "model":self.run.pair.0, "image":self.run.pair.1, "set":self.set, "why":self.why,
            "lease_left":left, "load_s":(self.load_s > 0.).then_some(self.load_s), "failure":self.failure, "restored":self.restored,
            "unsaved":self.stage == Stage::Reverted && matches!(self.restored, "known-good" | "safe"), "undone":self.undo, "crash":self.crash,
            "was":{"model":self.base.run.pair.0, "image":self.base.run.pair.1, "running":self.base.running}})
    }
}

enum Ask {
    Keep,
    Revert(&'static str), // why
    Next(Box<Trial>), // another trial in this one's place, with the same way back
}

#[derive(Default)]
struct Inner {
    trial: Option<Trial>,
    ask: Option<Ask>,
    closed: bool, // the gate
    longest: VecDeque<(Instant, usize)>,
    crashes: Vec<Instant>,
    called: Option<Instant>, // the last call of an agent
}

#[derive(Default)]
pub struct Tune {
    inner: Mutex<Inner>,
    active: AtomicUsize, // requests past the gate
}

// a request past the gate, until its response is out
struct Pass(Arc<App>);
impl Drop for Pass {
    fn drop(&mut self) {
        self.0.tune.active.fetch_sub(1, Ordering::AcqRel);
    }
}

fn conflict(message: impl Into<String>) -> ApiError {
    ApiError { status: StatusCode::CONFLICT, ..ApiError::bad(message, "") }
}

impl Tune {
    pub fn json(&self) -> Value {
        self.inner.lock().unwrap().trial.as_ref().map(Trial::json).unwrap_or_default()
    }

    // a trial is under way: its settings are not to be changed beside it
    pub fn on(&self) -> bool {
        self.inner.lock().unwrap().trial.as_ref().is_some_and(|t| !t.stage.over())
    }

    // a prompt's length
    pub fn saw(&self, tokens: usize) {
        let mut inner = self.inner.lock().unwrap();
        inner.longest.retain(|(at, n)| at.elapsed() < RECENT && *n > tokens);
        inner.longest.push_back((Instant::now(), tokens));
    }

    fn longest(&self) -> usize {
        let inner = self.inner.lock().unwrap();
        inner.longest.iter().filter(|(at, _)| at.elapsed() < RECENT).map(|(_, n)| *n).max().unwrap_or(0)
    }

    // the engine changes, or a trial's has just stopped and is about to
    fn shut(&self, app: &App) -> bool {
        let inner = self.inner.lock().unwrap();
        inner.closed || inner.trial.as_ref().is_some_and(|t| t.stage == Stage::Open) && app.backend.up().is_err()
    }

    pub async fn wait_open(&self, app: &App) {
        while self.shut(app) {
            sleep(Duration::from_millis(100)).await;
        }
    }

    fn edit<T>(&self, f: impl FnOnce(&mut Trial) -> T) -> T {
        f(self.inner.lock().unwrap().trial.as_mut().expect("a trial"))
    }

    // an agent's call: its trial's lease begins again
    fn renew(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.called = Some(Instant::now());
        if let Some(t) = inner.trial.as_mut() {
            t.until = Instant::now() + t.lease;
        }
    }

    pub fn called(&self) -> bool {
        self.inner.lock().unwrap().called.is_some_and(|t| t.elapsed() < RECENT)
    }

    fn gate(&self, closed: bool) {
        self.inner.lock().unwrap().closed = closed;
    }
}

fn pass(app: &Arc<App>) -> Option<Pass> {
    app.tune.active.fetch_add(1, Ordering::AcqRel);
    let pass = Pass(app.clone());
    (!app.tune.shut(app)).then_some(pass)
}

async fn enter(app: &Arc<App>) -> Pass {
    loop {
        app.tune.wait_open(app).await;
        if let Some(pass) = pass(app) {
            return pass;
        }
    }
}

// before the endpoints that need the engine: while it changes requests wait, streamed ones with a comment now and then,
// so that their clients do too
pub async fn gate(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    if let Some(pass) = pass(&app) {
        return hold(pass, next.run(request).await);
    }
    let (parts, data) = request.into_parts();
    let Ok(data) = to_bytes(data, 64 << 20).await else {
        return ApiError::bad("Cannot read the request body", "").into_response();
    };
    let stream = serde_json::from_slice::<Value>(&data).is_ok_and(|v| v["stream"] == true);
    let request = Request::from_parts(parts, Body::from(data));
    if !stream {
        let pass = enter(&app).await;
        return hold(pass, next.run(request).await);
    }
    let events = async_stream::stream! {
        let entered = enter(&app);
        tokio::pin!(entered);
        let _pass = loop {
            tokio::select! {
                pass = &mut entered => break pass,
                _ = sleep(Duration::from_secs(10)) => yield Ok::<_, axum::Error>(": the engine is starting\n\n".into()),
            }
        };
        let response = next.run(request).await;
        let ok = response.status().is_success();
        let mut parts = response.into_body().into_data_stream();
        if !ok {
            yield Ok("data: ".into());   // (the status is out already: the error is the stream's only event)
        }
        while let Some(part) = parts.next().await {
            yield part;
        }
        if !ok {
            yield Ok("\n\n".into());
        }
    };
    ([(header::CONTENT_TYPE, "text/event-stream"), (header::CACHE_CONTROL, "no-cache")], Body::from_stream(events)).into_response()
}

// an event stream's work goes on after its handler: the pass stays with it
fn hold(pass: Pass, response: Response) -> Response {
    let kind = response.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or_default();
    if !kind.starts_with("text/event-stream") {
        return response;
    }
    response.map(|b| {
        let mut parts = b.into_data_stream();
        Body::from_stream(async_stream::stream! {
            let _pass = pass;
            while let Some(part) = parts.next().await {
                yield part;
            }
        })
    })
}

// The task of a trial

enum Failure {
    Superseded,
    Failed(Value), // stage, phase, reason, log
}

fn failed(stage: &str, phase: &str, reason: impl Into<String>, log: Vec<String>) -> Failure {
    Failure::Failed(json!({"stage":stage, "phase":phase, "reason":reason.into(), "log":log}))
}

// until no reply is on the way, or DRAIN has passed
async fn quiet(app: &App) -> bool {
    let start = Instant::now();
    loop {
        if app.tune.active.load(Ordering::Acquire) == 0 && !app.backend.lock().busy() {
            return true;
        }
        if start.elapsed() > DRAIN {
            return false;
        }
        sleep(TICK).await;
    }
}

// a run started, ready and answering; at: Engine::runs as it should be before and is after
async fn start(app: &Arc<App>, run: Run, need: usize, at: &mut u64) -> std::result::Result<(), Failure> {
    {
        let mut engine = app.engine.lock().await;
        if engine.runs != *at {
            return Err(Failure::Superseded);
        }
        let done = engine.select(Change::Run(run)).await;
        *at = engine.runs;
        done.map_err(|e| failed("start", "", e.message, Vec::new()))?;
    }
    let (mut last, mut still) = (Default::default(), 0);
    loop {
        sleep(TICK).await;
        let engine = app.engine.lock().await;
        if engine.runs != *at {
            return Err(Failure::Superseded);
        }
        let phase = last_phase(&last);
        if !engine.error.is_empty() {
            return Err(failed("start", &phase, engine.error.clone(), engine.last_lines(30)));
        }
        if engine.ready() {
            break;
        }
        let progress = engine.progress();
        still += 1;
        if progress != last {
            let seen = progress.0.clone().or(last.0);
            (last, still) = ((seen, progress.1, progress.2), 0);
        } else if still > STALL {
            let reason = "No progress in five minutes: the engine hangs";
            return Err(failed("start", &phase, reason, engine.last_lines(30)));
        }
    }
    let ctx = app.backend.up().map(|(_, meta)| meta["ctx"].as_u64().unwrap_or(0) as usize).unwrap_or(0);
    if ctx > 0 && ctx < need {
        let reason = format!("The context came to {ctx} tokens, and a conversation of the last minutes needs {need}; short_context allows it");
        return Err(failed("context", "", reason, Vec::new()));
    }
    let answer = tokio::time::timeout(PROBE, probe(app)).await;
    let answer = answer.unwrap_or_else(|_| Err(ApiError::unavailable(format!("No reply to a test in {} seconds", PROBE.as_secs()))));
    if let Err(error) = answer {
        sleep(2 * TICK).await; // (the engine's exit, if that is why, has its reason by then)
        let engine = app.engine.lock().await;
        if engine.runs != *at {
            return Err(Failure::Superseded);
        }
        let reason = if engine.error.is_empty() { error.message } else { engine.error.clone() };
        return Err(failed("test", "", reason, engine.last_lines(30)));
    }
    Ok(())
}

fn last_phase(progress: &(Option<String>, u64, u64)) -> String {
    progress.0.clone().unwrap_or_default()
}

// a short reply, and a small picture
async fn probe(app: &Arc<App>) -> Result<()> {
    let (session, _) = app.backend.up()?;
    if !session.model.is_empty() {
        let ask = json!([{"role":"user", "content":"Name three colors."}]);
        let prompt = session.tokens.render(ask, plain(&session)).map_err(|e| ApiError::bad(e.to_string(), ""))?;
        let ids = session.tokens.encode(&prompt).map_err(|e| ApiError::bad(e.to_string(), ""))?;
        let sampling = Sampling::parse(&json!({"temperature":0}), session.tokens.vocab, &Value::Null)?;
        let stops = session.tokens.eos.iter().copied().collect::<Vec<_>>();
        let submit = Submit { ids: &ids, maximum: 16, sampling: &sampling, stops: &stops, pictures: &[], keep: &[], think: None };
        let mut generation = app.backend.submit(&session, submit)?;
        while let Token::Id(_) = generation.next().await? {}
    }
    if session.image.is_some() {
        let ask = json!({"prompt":"A photo of a cat", "size":"256x256", "quality":"low"});
        let response = crate::images::generate(State(app.clone()), Ok(Json(ask))).await?;
        if !response.status().is_success() {
            return Err(ApiError::unavailable("The image model did not draw a test picture"));
        }
    }
    Ok(())
}

// the settings a run that worked had, where the file's differ, and its packages
async fn known_good(app: &App) -> Option<Run> {
    let good: Value = serde_json::from_slice(&std::fs::read(crate::paths::data().join("known-good.json")).ok()?).ok()?;
    let key = |k: &str| good[k].as_str().map(str::to_owned);
    let pair = (key("model"), key("image"));
    if [&pair.0, &pair.1].into_iter().flatten().any(|k| !engine::package(k).is_some_and(|p| p.path.is_file())) || pair == (None, None) {
        return None;
    }
    let now = app.engine.lock().await.settings_of(&pair, &Values::new(), None).await.ok()?;
    let over = items(&now)
        .filter(|i| i["src"] != "cli" && (i["cls"] != "live" || tunable(i["key"].as_str().unwrap_or_default())))
        .filter_map(|i| Some((i["key"].as_str()?.to_owned(), i["value"].as_str()?, good["settings"][i["key"].as_str()?].as_str()?.to_owned())))
        .filter(|(key, now, was)| now != was && !["model", "image_model", "image_loras", "ipc", "kv_dir", "stats"].contains(&key.as_str()))
        .map(|(key, _, was)| (key, was))
        .collect();
    Some(Run { pair, over, temp: true })
}

fn items(config: &Value) -> impl Iterator<Item = &Value> {
    config["items"].as_array().into_iter().flatten()
}

fn value<'a>(config: &'a Value, key: &str) -> Option<&'a str> {
    items(config).find(|i| i["key"] == key)?["value"].as_str()
}

// every tunable setting at its default, without images
async fn safe(app: &App, pair: &Pair) -> Option<Run> {
    let pair = if pair.0.is_some() { (pair.0.clone(), None) } else { pair.clone() };
    let now = app.engine.lock().await.settings_of(&pair, &Values::new(), None).await.ok()?;
    let mut over: Values = items(&now)
        .filter_map(|i| Some((i["key"].as_str()?.to_owned(), i["default"].as_str()?.to_owned())))
        .filter(|(k, _)| tunable(k))
        .collect();
    over.insert("vision".into(), "0".into());
    Some(Run { pair, over, temp: true })
}

// back to what ran before, else to what last worked, else to careful settings; the name of what runs now. skip: not the first
// so many of them
async fn restore(app: &Arc<App>, base: &Base, at: &mut u64, skip: usize) -> std::result::Result<&'static str, Failure> {
    if !base.running {
        let mut engine = app.engine.lock().await;
        if engine.runs != *at {
            return Err(Failure::Superseded);
        }
        engine.park(base.run.pair.clone(), base.error.clone()).await;
        return Ok("stopped");
    }
    for name in ["previous", "known-good", "safe"].into_iter().skip(skip) {
        let run = match name {
            "previous" => Some(base.run.clone()),
            "known-good" => known_good(app).await,
            _ => safe(app, &base.run.pair).await,
        };
        let Some(run) = run else { continue };
        match start(app, run, 0, at).await {
            Ok(()) => return Ok(name),
            Err(Failure::Superseded) => return Err(Failure::Superseded),
            Err(Failure::Failed(why)) => crate::note(&format!("trial: the {name} settings did not start: {}", why["reason"])),
        }
    }
    Ok("nothing") // (the last one's error shows)
}

async fn drive(app: Arc<App>) {
    let tune = &app.tune;
    let mut at = app.engine.lock().await.runs;
    let mut replaces = false; // a trial that is still the engine's
    'trial: loop {
        tune.gate(true);
        let t = tune.edit(|t| t.clone());
        journal(Some(&t));
        if !quiet(&app).await && !t.interrupt {
            tune.edit(|t| t.failure = json!({"stage":"drain", "reason":"Replies are still being written; interrupt cuts them off"}));
            if replaces {
                return revert(&app, &mut at).await;
            }
            return end(&app, Stage::Refused);
        }
        tune.edit(|t| t.stage = Stage::Starting);
        let need = if t.short_context { 0 } else { (tune.longest() + ROOM).min(t.base.ctx) };
        let begun = Instant::now();
        match start(&app, t.run.clone(), need, &mut at).await {
            Ok(()) => {}
            Err(Failure::Superseded) => return end(&app, Stage::Superseded),
            Err(Failure::Failed(why)) => {
                tune.edit(|t| t.failure = why);
                return revert(&app, &mut at).await;
            }
        }
        tune.edit(|t| {
            (t.stage, t.load_s) = (Stage::Open, begun.elapsed().as_secs_f64().round());
            t.until = Instant::now() + t.lease;
        });
        tune.gate(false);
        let (mut beat, mut quiet_for) = (None, 0);
        loop {
            sleep(TICK).await;
            {
                let engine = app.engine.lock().await;
                if engine.runs != at {
                    return end(&app, Stage::Superseded);
                }
                let last = app.backend.lock().beat;
                (beat, quiet_for) = (last, if last == beat { quiet_for + 1 } else { 0 });
                let silent = quiet_for > SILENCE;
                if !engine.error.is_empty() || silent {
                    let reason = if silent { "The engine hangs: nothing came from it in two minutes".into() } else { engine.error.clone() };
                    let why = json!({"stage":"run", "reason":reason, "log":engine.last_lines(30)});
                    tune.edit(|t| t.failure = why);
                    drop(engine);
                    return revert(&app, &mut at).await;
                }
            }
            let ask = {
                let mut inner = tune.inner.lock().unwrap();
                let ask = inner.ask.take();
                if let (Some(Ask::Keep), Some(t)) = (&ask, &mut inner.trial) {
                    t.stage = Stage::Keeping;
                }
                ask
            };
            match ask {
                Some(Ask::Keep) => match save(&app).await {
                    Ok(()) => return end(&app, Stage::Kept),
                    Err(e) => tune.edit(|t| (t.stage, t.failure) = (Stage::Open, json!({"stage":"keep", "reason":e.message}))),
                },
                Some(Ask::Revert(why)) => {
                    tune.edit(|t| t.failure = json!({"stage":"revert", "reason":why}));
                    return revert(&app, &mut at).await;
                }
                Some(Ask::Next(next)) => {
                    record(&tune.json(), "replaced");
                    tune.edit(|t| *t = *next);
                    replaces = true;
                    continue 'trial;
                }
                None if tune.edit(|t| t.until < Instant::now()) => {
                    tune.edit(|t| t.failure = json!({"stage":"lease", "reason":"Nobody kept it in time"}));
                    return revert(&app, &mut at).await;
                }
                None => {}
            }
        }
    }
}

async fn revert(app: &Arc<App>, at: &mut u64) {
    let tune = &app.tune;
    tune.gate(true);
    tune.edit(|t| t.stage = Stage::Reverting);
    if app.backend.up().is_ok() {
        quiet(app).await;
    }
    let base = tune.edit(|t| t.base.clone());
    match restore(app, &base, at, 0).await {
        Ok(name) => {
            tune.edit(|t| t.restored = name);
            end(app, Stage::Reverted);
        }
        Err(_) => end(app, Stage::Superseded),
    }
}

// a kept trial taken back: the file gets its old values while no engine runs (one would write its own over them)
async fn undo(app: Arc<App>) {
    let tune = &app.tune;
    let mut at = app.engine.lock().await.runs;
    let t = tune.edit(|t| {
        (t.stage, t.undo) = (Stage::Reverting, true);
        t.clone()
    });
    tune.gate(true);
    quiet(&app).await;
    let old: Values = t.set.keys().filter_map(|k| Some((k.clone(), value(t.base.file.as_ref()?, k)?.to_owned()))).collect();
    {
        let mut engine = app.engine.lock().await;
        if engine.runs != at {
            return end(&app, Stage::Superseded);
        }
        engine.park(t.run.pair.clone(), String::new()).await;
        at = engine.runs;
        if let Err(e) = engine.offline(Some(&json!(old))).await {
            crate::note(&format!("trial: the old settings are not saved: {e:#}"));
        }
    }
    let base = if t.base.running { t.base.clone() } else { Base { run: Run { pair: t.run.pair.clone(), ..Run::default() }, running: true, ..t.base.clone() } };
    match restore(&app, &base, &mut at, 0).await {
        Ok(name) => {
            tune.edit(|t| t.restored = name);
            end(&app, Stage::Reverted);
        }
        Err(_) => end(&app, Stage::Superseded),
    }
}

// an engine that crashed outside a trial, started again: as it was; after a second crash within ten minutes with what last
// worked (what it ran may be that), and after a third it stays stopped
pub async fn revive(app: &Arc<App>) {
    let (base, mut at) = {
        let engine = app.engine.lock().await;
        let run = Run { pair: engine.pair(), over: engine.over.clone(), temp: engine.temp };
        (Base { run, running: true, error: engine.error.clone(), ..Base::default() }, engine.runs)
    };
    let failure = json!({"stage":"run", "reason":base.error, "log":app.engine.lock().await.last_lines(30)});
    let crashes = {
        let mut inner = app.tune.inner.lock().unwrap();
        if inner.trial.as_ref().is_some_and(|t| !t.stage.over()) {
            return; // (drive has it)
        }
        inner.crashes.retain(|t| t.elapsed() < RECENT);
        inner.crashes.push(Instant::now());
        let crashes = inner.crashes.len();
        inner.closed = crashes < 3;
        inner.trial = Some(Trial {
            id: crate::unix_nanos() / 1_000_000_000,
            run: base.run.clone(),
            set: Values::new(),
            why: String::new(),
            interrupt: false,
            short_context: true,
            lease: RECENT,
            until: Instant::now(),
            stage: Stage::Reverting,
            base: base.clone(),
            failure,
            restored: "",
            load_s: 0.,
            undo: false,
            crash: true,
        });
        crashes
    };
    if crashes >= 3 {
        app.tune.edit(|t| t.restored = "nothing");
        return end(app, Stage::Reverted);
    }
    let app = app.clone();
    tokio::spawn(async move {
        match restore(&app, &base, &mut at, crashes - 1).await {
            Ok(name) => {
                app.tune.edit(|t| t.restored = name);
                end(&app, Stage::Reverted);
            }
            Err(_) => end(&app, Stage::Superseded),
        }
    });
}

fn end(app: &App, stage: Stage) {
    let trial = {
        let mut inner = app.tune.inner.lock().unwrap();
        inner.closed = false;
        inner.ask = None;
        let t = inner.trial.as_mut().unwrap();
        t.stage = stage;
        t.json()
    };
    record(&trial, stage.name());
    journal(None);
}

// what runs with settings that are not in the file gets them there
async fn save(app: &App) -> Result<()> {
    let (over, pair) = {
        let engine = app.engine.lock().await;
        (engine.over.clone(), engine.pair())
    };
    if !over.is_empty() {
        let (session, _) = app.backend.up()?;
        let sent = session.memory.send(ipc::SET, json!(over).to_string().as_bytes());
        sent.map_err(|e| ApiError::unavailable(e.to_string()))?;
        session.sets.fetch_add(1, Ordering::Relaxed);
        applied(app).await;
    }
    let mut engine = app.engine.lock().await;
    let file = engine.settings_of(&pair, &Values::new(), None).await.map_err(|e| ApiError::unavailable(format!("{e:#}")))?;
    // (a front-end argument hides the file's value until kept drops it)
    let lost = over.iter().find(|(k, v)| items(&file).any(|i| i["key"] == k.as_str() && i["src"] != "cli" && i["value"] != v.as_str()));
    if let Some((key, _)) = lost {
        return Err(ApiError::unavailable(format!("{key} did not get into the settings file; engine.log may say why")));
    }
    engine.kept();
    Ok(())
}

// Its records: tune-trial.json while a trial is under way, and tune-history.jsonl

const HISTORY: &str = "tune-history.jsonl";
const JOURNAL: &str = "tune-trial.json";

fn journal(trial: Option<&Trial>) {
    let _ = match trial {
        Some(t) => crate::paths::write(JOURNAL, &t.json().to_string()),
        None => std::fs::remove_file(crate::paths::data().join(JOURNAL)),
    };
}

fn history() -> Vec<Value> {
    let text = std::fs::read_to_string(crate::paths::data().join(HISTORY)).unwrap_or_default();
    text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect()
}

fn record(trial: &Value, state: &str) {
    let mut trial = trial.clone();
    trial["state"] = json!(state);
    trial["ended"] = json!(crate::unix_nanos() / 1_000_000_000);
    let mut all = history();
    all.push(trial);
    let lines: Vec<String> = all[all.len().saturating_sub(200)..].iter().map(Value::to_string).collect();
    let _ = crate::paths::write(HISTORY, &(lines.join("\n") + "\n"));
}

// a trial the app's last run did not end: the file never had its settings
pub fn recover() {
    let path = crate::paths::data().join(JOURNAL);
    if let Some(trial) = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()) {
        record(&trial, "interrupted");
        let _ = std::fs::remove_file(path);
    }
}

// The endpoints

// wait for what is under way to end, at most the query's wait (seconds)
async fn settled(app: &App, wait: f64) -> Json<Value> {
    let end = Instant::now() + Duration::from_secs_f64(wait.clamp(0., 1800.));
    loop {
        let busy = {
            let inner = app.tune.inner.lock().unwrap();
            inner.ask.is_some() || inner.trial.as_ref().is_some_and(|t| t.stage.moving())
        };
        if !busy || Instant::now() >= end {
            return Json(app.tune.json());
        }
        sleep(Duration::from_millis(100)).await;
    }
}

fn wait(request: &Value) -> Result<f64> {
    crate::api::number(request, "wait", 100., 0., 1800., false)
}

pub async fn trial_get(State(app): State<Arc<App>>, Query(q): Query<HashMap<String, String>>) -> Json<Value> {
    app.tune.renew();
    settled(&app, q.get("wait").and_then(|w| w.parse().ok()).filter(|w: &f64| w.is_finite()).unwrap_or(0.)).await
}

pub async fn history_get() -> Json<Value> {
    Json(json!(history()))
}

pub async fn settings_get(State(app): State<Arc<App>>) -> Json<Value> {
    app.tune.renew();
    let frame = app.backend.lock().frames.get(&ipc::CONFIG).map(|r| r.body.clone()).unwrap_or_default();
    let config: Value = serde_json::from_slice(&frame).unwrap_or_default();
    let list = items(&config).filter(|i| tunable(i["key"].as_str().unwrap_or_default())).map(|i| {
        let key = i["key"].as_str().unwrap_or_default();
        json!({"key":key, "value":i["value"], "default":i["default"], "from":i["src"], "type":i["type"], "choices":i["choices"],
            "per_model":i["per_model"], "changes_output":OUTPUT.contains(&key), "help":i["help"]})
    });
    Json(json!(list.collect::<Vec<_>>()))
}

// what a request asks to run: set, model and image over what runs now, or with a trial open over what ran before it
struct Asked {
    base: Base,
    pair: Pair,
    set: Values,  // as the engine reads them
    over: Values, // with those that were over the file's before
}

async fn asked(app: &App, request: &Value, open: Option<&Trial>) -> Result<Asked> {
    let empty = serde_json::Map::new();
    let asked = match request.get("set") {
        None | Some(Value::Null) => &empty,
        Some(set) => set.as_object().ok_or_else(|| ApiError::bad("set must be an object of settings", "set"))?,
    };
    for key in asked.keys() {
        if !tunable(key) {
            return Err(ApiError::bad(format!("{key} is not a setting a trial can change; GET /tune/settings lists those"), "set"));
        }
        if OUTPUT.contains(&key.as_str()) && request["allow_output_changes"] != true {
            return Err(ApiError::bad(format!("{key} changes what the model writes: ask the user, then set allow_output_changes"), "set"));
        }
    }
    let engine = app.engine.lock().await;
    let base = match open {
        Some(t) => t.base.clone(),
        None => Base {
            run: Run { pair: engine.pair(), over: engine.over.clone(), temp: engine.temp },
            running: engine.running(),
            error: engine.error.clone(),
            ctx: app.backend.up().map(|(_, meta)| meta["ctx"].as_u64().unwrap_or(0) as usize).unwrap_or(0),
            file: None,
        },
    };
    let mut pair = open.map(|t| t.run.pair.clone()).unwrap_or(base.run.pair.clone());
    for (key, slot) in [("model", &mut pair.0), ("image", &mut pair.1)] {
        *slot = match request.get(key) {
            None => continue,
            Some(Value::Null) => None,
            Some(name) => {
                let found = name.as_str().and_then(engine::package).filter(|p| p.model.image == (key == "image") && p.path.is_file());
                Some(found.ok_or_else(|| ApiError::bad(format!("No installed {key} package {name}; GET /tune/status lists them"), key))?.key)
            }
        };
    }
    if pair == (None, None) {
        return Err(ApiError::bad("No model is loaded: name one", "model"));
    }

    // the engine's own reading of the values
    let mut over = base.run.over.clone();
    let mut set: Values = asked.iter().map(|(k, v)| (k.clone(), words(v))).collect();
    over.extend(set.clone());
    let config = engine.settings_of(&pair, &over, None).await.map_err(|e| ApiError::unavailable(format!("Cannot read the settings: {e:#}")))?;
    for (key, value) in &mut set {
        let item = items(&config).find(|i| i["key"] == key.as_str()).filter(|i| i["src"] == "cli");
        let item = item.ok_or_else(|| ApiError::bad(format!("Bad value for {key}: {value}"), "set"))?;
        *value = item["value"].as_str().unwrap_or_default().to_owned();
    }
    over.extend(set.clone());
    Ok(Asked { base, pair, set, over })
}

// a value as the engine's arguments have it: a list as its items with commas
fn words(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(list) => list.iter().map(words).collect::<Vec<_>>().join(","),
        v => v.to_string(),
    }
}

pub async fn trial_post(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    app.tune.renew();
    let wait = wait(&request)?;
    let flag = |key: &str| request[key] == true;
    let lease = crate::api::number(&request, "lease", 600., 60., 3600., false)?;
    let open = {
        let inner = app.tune.inner.lock().unwrap();
        inner.trial.clone().filter(|t| !t.stage.over())
    };
    if let Some(t) = &open
        && (t.stage != Stage::Open || request["replace"].as_u64() != Some(t.id))
    {
        return Err(conflict(format!("Trial {} is {}: keep or revert it first, or once it is open replace it with \"replace\":{}", t.id, t.stage.name(), t.id)));
    }
    let Asked { base, pair, set, over } = asked(&app, &request, open.as_ref()).await?;
    if set.is_empty() && pair == base.run.pair {
        return Err(ApiError::bad("Nothing to try: name settings in set, or another model", "set"));
    }
    let file = app.engine.lock().await.settings_of(&pair, &Values::new(), None).await;
    let file = file.map_err(|e| ApiError::unavailable(format!("Cannot read the settings: {e:#}")))?;
    let need = (app.tune.longest() + ROOM).min(base.ctx);
    if let Some(n) = set.get("context").and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0 && n < need)
        && !flag("short_context")
    {
        return Err(ApiError::bad(format!("A conversation of the last minutes needs {need} tokens of context, not {n}: it could not go on; short_context allows it"), "set"));
    }

    let trial = Trial {
        id: crate::unix_nanos() / 1_000_000_000,
        run: Run { pair, over, temp: true },
        set,
        why: request["why"].as_str().unwrap_or_default().chars().take(500).collect(),
        interrupt: flag("interrupt"),
        short_context: flag("short_context"),
        lease: Duration::from_secs_f64(lease),
        until: Instant::now(),
        stage: Stage::Draining,
        base: Base { file: Some(file), ..base },
        failure: Value::Null,
        restored: "",
        load_s: 0.,
        undo: false,
        crash: false,
    };
    {
        let mut inner = app.tune.inner.lock().unwrap();
        let now = inner.trial.as_ref().filter(|t| !t.stage.over()).map(|t| (t.id, t.stage));
        if now != open.as_ref().map(|t| (t.id, Stage::Open)) || inner.ask.is_some() {
            return Err(conflict("Another trial began or ended meanwhile"));
        }
        if open.is_some() {
            inner.ask = Some(Ask::Next(Box::new(trial)));
        } else {
            inner.trial = Some(trial);
            tokio::spawn(drive(app.clone()));
        }
    }
    Ok(settled(&app, wait).await)
}

// keep an open trial, or the settings a recovery found
pub async fn keep_post(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    let wait = wait(&request)?;
    let unsaved = {
        let mut inner = app.tune.inner.lock().unwrap();
        let t = named(&inner, &request)?;
        let unsaved = t.json()["unsaved"] == true;
        if t.stage != Stage::Open && !unsaved {
            return Err(conflict(format!("Trial {} is {}", t.id, t.stage.name())));
        }
        if !unsaved {
            inner.ask = Some(Ask::Keep);
        }
        unsaved
    };
    if unsaved {
        save(&app).await?;
        app.tune.edit(|t| t.restored = "previous"); // (saved: nothing is left to keep)
    }
    let done = settled(&app, wait).await;
    match done["failure"]["stage"] == "keep" {
        true => Err(ApiError::unavailable(done["failure"]["reason"].as_str().unwrap_or_default())),
        false => Ok(done),
    }
}

// take an open trial back, or the last one kept
pub async fn revert_post(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    let wait = wait(&request)?;
    let unchanged = {
        let engine = app.engine.lock().await;
        (engine.pair(), engine.temp)
    };
    {
        let mut inner = app.tune.inner.lock().unwrap();
        let t = named(&inner, &request)?;
        match t.stage {
            Stage::Open => inner.ask = Some(Ask::Revert("Taken back by request")),
            Stage::Kept if unchanged == (t.run.pair.clone(), false) => {
                inner.trial.as_mut().unwrap().stage = Stage::Reverting;
                tokio::spawn(undo(app.clone()));
            }
            _ => return Err(conflict(format!("Trial {} is {}: nothing to take back", t.id, t.stage.name()))),
        }
    }
    Ok(settled(&app, wait).await)
}

// the request's trial by its id, or whichever there is
fn named<'a>(inner: &'a Inner, request: &Value) -> Result<&'a Trial> {
    let t = inner.trial.as_ref().ok_or_else(|| conflict("There is no trial"))?;
    if request["id"].as_u64().is_some_and(|id| id != t.id) {
        return Err(conflict(format!("The last trial is {}", t.id)));
    }
    Ok(t)
}

// What an agent reads

// the guide
pub async fn guide() -> Response {
    ([(header::CONTENT_TYPE, "text/markdown; charset=utf-8")], include_str!("../../TUNE.md")).into_response()
}

pub async fn status_get(State(app): State<Arc<App>>) -> Json<Value> {
    app.tune.renew();
    fresh(&app).await;
    let mut engine = app.engine.lock().await.state();
    let installed: Vec<Value> = engine["models"].as_array().into_iter().flatten().filter(|m| m["available"] == true)
        .map(|m| json!({"key":m["id"], "name":m["name"], "image":m["image"],
            "gib":engine::package(m["id"].as_str().unwrap_or("")).and_then(|p| p.path.metadata().ok()).map(|f| f.len() >> 30)})).collect();
    if let Some(map) = engine.as_object_mut() {
        map.remove("models");
        map.remove("pid");
    }
    let (hello, config, sys) = {
        let state = app.backend.lock();
        let frame = |kind: u16| state.frames.get(&kind).and_then(|f| serde_json::from_slice::<Value>(&f.body).ok()).unwrap_or_default();
        (state.meta.clone().unwrap_or_default(), frame(ipc::CONFIG), frame(ipc::SYS))
    };
    let mib = |v: &Value| v.as_u64().unwrap_or(0) >> 20;
    let gpus: Vec<Value> = sys["gpus"].as_array().into_iter().flatten().enumerate()
        .map(|(i, g)| json!({"gpu":i, "name":g["name"], "vram_mib":mib(&g["mem_total"]), "used_mib":mib(&g["mem_used"]), "display":g["display_active"]})).collect();
    let set: serde_json::Map<String, Value> = items(&config).filter(|i| i["value"] != i["default"] && tunable(i["key"].as_str().unwrap_or_default()))
        .map(|i| (i["key"].as_str().unwrap_or_default().to_owned(), i["value"].clone())).collect();
    let running = (!hello.is_null()).then(|| json!({"context":hello["ctx"], "slots":hello["slots"], "kv_pages":hello["kv_pages"],
        "kv_page_tokens":hello["kv_page_tokens"], "kv_format":hello["kv_format"], "layer_bounds":hello["bounds"],
        "gpus_in_layer_order":hello["memory"]["devices"].as_array().into_iter().flatten().map(|d| d["gpu"].clone()).collect::<Vec<_>>(),
        "vision_max_tokens":hello["vision"], "drafting_streams":hello["mtp_streams"]}));
    let mut speed = app.speed.state.lock().unwrap().clone();
    if let Some(map) = speed.as_object_mut() {
        map.remove("settings");
    }
    let mut trial = app.tune.json();
    if let Some(map) = trial.as_object_mut() {
        map.remove("log");
    }
    Json(json!({"version":crate::update::VERSION, "engine":engine, "running":running, "settings_not_default":set, "gpus":gpus,
        "ram_mib":{"total":mib(&sys["ram_total"]), "free":mib(&sys["ram_total"]).saturating_sub(mib(&sys["ram_used"]))}, "cores":sys["cores"],
        "installed":installed, "trial":trial, "last_measure":speed}))
}

// machine metrics no older than a second or two: they are sampled for browsers and for agents that called lately
async fn fresh(app: &App) {
    let taken = |app: &App| {
        let state = app.backend.lock();
        let sys = state.frames.get(&ipc::SYS).and_then(|f| serde_json::from_slice::<Value>(&f.body).ok());
        sys.and_then(|s| s["t"].as_f64()).unwrap_or(0.)
    };
    let now = crate::unix_nanos() as f64 / 1e9;
    for _ in 0..30 {
        if taken(app) > now - 1.5 {
            break;
        }
        sleep(Duration::from_millis(100)).await;
    }
}

fn observed(app: &App, seconds: u64) -> Value {
    let state = app.backend.lock();
    let active = state.seqs.values().map(|q| json!({"prompt":q["prompt"], "generated":q["gen"], "max":q["max"]})).collect();
    state.log.report(seconds, &state.frames, active, state.waiting.len())
}

pub async fn observe_get(State(app): State<Arc<App>>, Query(q): Query<HashMap<String, String>>) -> Result<Json<Value>> {
    app.tune.renew();
    app.backend.up()?;
    fresh(&app).await;
    let seconds = q.get("seconds").and_then(|s| s.parse().ok()).unwrap_or(60);
    Ok(Json(observed(&app, seconds.clamp(5, 300))))
}

// a second of the timeline as text, every lane 5 ms a character; test: with a test query running
pub async fn timeline_get(State(app): State<Arc<App>>, Query(q): Query<HashMap<String, String>>) -> Result<String> {
    app.tune.renew();
    let _test = if q.get("test").is_some_and(|t| t == "true" || t == "1") {
        let (session, _) = app.backend.ready()?;
        let ask = json!([{"role":"user", "content":"Tell a long story about a cat who keeps a lighthouse."}]);
        let prompt = session.tokens.render(ask, plain(&session)).map_err(|e| ApiError::bad(e.to_string(), ""))?;
        let ids = session.tokens.encode(&prompt).map_err(|e| ApiError::bad(e.to_string(), ""))?;
        let sampling = Sampling::parse(&json!({"temperature":0}), session.tokens.vocab, &Value::Null)?;
        let submit = Submit { ids: &ids, maximum: 2000, sampling: &sampling, stops: &[], pictures: &[], keep: &[], think: None };
        let mut generation = app.backend.submit(&session, submit)?;
        for _ in 0..8 {
            tokio::time::timeout(PROBE, generation.next()).await.map_err(|_| ApiError::unavailable("The test query did not start"))??;
        }
        Some(generation) // (cancelled when dropped)
    } else {
        None
    };
    crate::snapshot::overview(&app.backend).await
}

// the speed test (one stream, then every slot), and what the engine did meanwhile; waits for it
pub async fn measure_post(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    body(request)?;
    app.tune.renew();
    fresh(&app).await;
    let begun = Instant::now();
    // (a request just cancelled takes a step or two to end)
    while !app.backend.lock().seqs.is_empty() && begun.elapsed() < Duration::from_secs(5) {
        sleep(Duration::from_millis(100)).await;
    }
    app.speed.start(app.backend.clone())?;
    let done = loop {
        sleep(TICK).await;
        let state = app.speed.state.lock().unwrap().clone();
        if state["status"] != "running" {
            break state;
        }
    };
    app.tune.renew();
    let mut seen = observed(&app, begun.elapsed().as_secs() + 1);
    if let Some(map) = seen.as_object_mut() {
        map.retain(|k, _| ["notes", "gpus", "cpu", "disk", "experts", "ngrams", "speed"].contains(&k.as_str()));
    }
    Ok(Json(json!({"status":done["status"], "phase":done["phase"], "single":done["single"], "loaded":done["loaded"], "seen":seen})))
}

// what a start with these settings would take, without starting anything
pub async fn plan_post(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    app.tune.renew();
    let open = app.tune.inner.lock().unwrap().trial.clone().filter(|t| t.stage == Stage::Open);
    let Asked { pair, set, over, .. } = asked(&app, &request, open.as_ref()).await?;
    fresh(&app).await;
    // a GPU no engine of this run of the app was on: what is free now, less what Windows and CUDA keep
    let (free, pace): (Vec<String>, Vec<String>) = {
        let state = app.backend.lock();
        let sys: Value = state.frames.get(&ipc::SYS).and_then(|f| serde_json::from_slice(&f.body).ok()).unwrap_or_default();
        let gpus = sys["gpus"].as_array().cloned().unwrap_or_default();
        gpus.iter().enumerate().map(|(i, g)| {
            let now = g["mem_total"].as_u64().unwrap_or(0).saturating_sub(g["mem_used"].as_u64().unwrap_or(0)).saturating_sub(3 << 29);
            let gpu = i as u64;
            ((state.free.get(&gpu).copied().unwrap_or(now) >> 20).to_string(), state.pace.get(&gpu).copied().unwrap_or(0).to_string())
        }).collect()
    };
    let command = app.engine.lock().await.command(&pair, &over, vec!["--mode".into(), "plan".into(), "--free-mib".into(), free.join(","), "--layer-ns".into(), pace.join(",")]);
    let mut plan = engine::run(command).await.unwrap_or_else(|e| json!({"fits":false, "reason":format!("{e:#}")}));
    for gpu in plan["gpus"].as_array_mut().into_iter().flatten() {
        for (key, v) in gpu.as_object_mut().into_iter().flatten() {
            if !["gpu", "layers", "experts_resident"].contains(&key.as_str()) {
                *v = json!(v.as_f64().map(|b| (b / 1048576.).round() as i64));
            }
        }
    }
    if let Some(bytes) = plan.as_object_mut().and_then(|p| p.remove("cpu_expert_bytes")) {
        plan["experts_in_ram_mib"] = json!(bytes.as_u64().unwrap_or(0) >> 20);
    }
    plan["model"] = json!(pair.0);
    plan["image"] = json!(pair.1);
    plan["set"] = json!(set);
    Ok(Json(plan))
}
