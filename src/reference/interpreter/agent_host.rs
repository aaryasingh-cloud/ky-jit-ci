//! Test262 multi-agent host (`$262.agent`): real OS threads, one
//! `Interpreter` per agent, `SharedArrayBuffer` backing stores shared across
//! threads, cross-thread `Atomics.wait`/`notify` on a condvar, and the
//! broadcast/report transmit queues. Host contract: test262/INTERPRETING.md.
//!
//! Only primitives cross agent threads (`BroadcastValue`); heap objects are
//! per-interpreter and are never shared. The parent interpreter owns the
//! `Arc<AgentHost>` and shuts it down in its `Drop` (agent threads are
//! joined there); each agent interpreter carries its `agent_id`.

use super::{Interpreter, Value};
use crate::runtime::buffer::SharedBacking;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// A broadcast payload that can cross agent threads: primitives only.
#[derive(Debug, Clone)]
pub enum BroadcastValue {
    Num(f64),
    Int(i32),
    BigInt(String), // decimal digits
}

pub struct AgentRecord {
    /// Set by the agent thread before it evaluates its script (`start`
    /// blocks until this is true).
    pub started: bool,
    /// Cleared by `leaving()` or shutdown.
    pub alive: bool,
    /// Whether the latest broadcast has been retrieved from the inbox.
    pub retrieved: bool,
    pub inbox: VecDeque<(Arc<SharedBacking>, Option<BroadcastValue>)>,
    pub handle: Option<std::thread::JoinHandle<()>>,
}

pub struct HostState {
    pub agents: HashMap<u64, AgentRecord>,
    /// Transmit queue shared by all agents; the parent drains it via
    /// `getReport`.
    pub reports: VecDeque<String>,
    /// Every SharedArrayBuffer backing created in any agent, so shutdown
    /// can wake blocked waiters.
    pub backings: Vec<Arc<SharedBacking>>,
    pub shutdown: bool,
}

pub struct AgentHost {
    pub state: Mutex<HostState>,
    pub cond: Condvar,
    start_epoch: Instant,
    next_agent: AtomicU64,
}

impl AgentHost {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(HostState {
                agents: HashMap::new(),
                reports: VecDeque::new(),
                backings: Vec::new(),
                shutdown: false,
            }),
            cond: Condvar::new(),
            start_epoch: Instant::now(),
            next_agent: AtomicU64::new(1),
        }
    }

    /// `DOMHighResTimeStamp`-style monotonic milliseconds shared by all
    /// agents (one process-wide epoch).
    pub fn monotonic_now(&self) -> f64 {
        self.start_epoch.elapsed().as_secs_f64() * 1000.0
    }

    pub fn register_backing(&self, b: Arc<SharedBacking>) {
        self.state.lock().unwrap().backings.push(b);
    }

    /// Parent side of `$262.agent.start(script)`: spawn the agent thread
    /// and block until the agent signals it is running (the signal is sent
    /// before the script is evaluated, per the host contract).
    pub fn start_agent(self: &Arc<Self>, script: String) -> Result<Value, String> {
        let id = self.next_agent.fetch_add(1, Ordering::Relaxed);
        {
            let mut st = self.state.lock().unwrap();
            st.agents.insert(id, AgentRecord {
                started: false, alive: true, retrieved: true,
                inbox: VecDeque::new(), handle: None,
            });
        }
        let host = self.clone();
        let handle = std::thread::Builder::new()
            .stack_size(512 * 1024 * 1024)
            .spawn(move || agent_main(host, id, script))
            .map_err(|e| format!("Error: could not spawn agent thread: {e}"))?;
        {
            let mut st = self.state.lock().unwrap();
            if let Some(a) = st.agents.get_mut(&id) { a.handle = Some(handle); }
        }
        let mut st = self.state.lock().unwrap();
        while !st.shutdown && !st.agents.get(&id).map_or(true, |a| a.started) {
            st = self.cond.wait(st).unwrap();
        }
        Ok(Value::Undefined)
    }

    /// Parent side of `$262.agent.broadcast(sab[, int])`: queue the backing
    /// for every alive agent and block until each has retrieved it.
    pub fn broadcast(self: &Arc<Self>, backing: Arc<SharedBacking>, val: Option<BroadcastValue>) -> Result<Value, String> {
        let mut st = self.state.lock().unwrap();
        for a in st.agents.values_mut() {
            if a.alive {
                a.retrieved = false;
                a.inbox.push_back((backing.clone(), val.clone()));
            }
        }
        drop(st);
        self.cond.notify_all();
        let mut st = self.state.lock().unwrap();
        loop {
            if st.shutdown { break; }
            if st.agents.values().all(|a| !a.alive || a.retrieved) { break; }
            st = self.cond.wait(st).unwrap();
        }
        Ok(Value::Undefined)
    }

    /// Parent side of `$262.agent.getReport()`: non-blocking read of the
    /// next report from any agent, or null.
    pub fn get_report(&self) -> Option<String> {
        self.state.lock().unwrap().reports.pop_front()
    }

    /// Agent side of `$262.agent.report(msg)`: append to the transmit queue.
    pub fn report(&self, msg: String) {
        {
            let mut st = self.state.lock().unwrap();
            st.reports.push_back(msg);
        }
        self.cond.notify_all();
    }

    /// Agent side of `$262.agent.leaving()`: the agent is done and may be
    /// terminated; it no longer counts for broadcast retrieval.
    pub fn set_leaving(&self, id: u64) {
        {
            let mut st = self.state.lock().unwrap();
            if let Some(a) = st.agents.get_mut(&id) { a.alive = false; }
        }
        self.cond.notify_all();
    }

    /// Shut the host down: wake every blocked `Atomics.wait` (via the
    /// backings) and every agent waiting for a broadcast, then join all
    /// agent threads. Idempotent; called from the parent's `Drop`.
    pub fn shutdown(&self) {
        let (backings, handles) = {
            let mut st = self.state.lock().unwrap();
            if st.shutdown {
                // A second call still joins any handles taken by the first.
                let handles: Vec<_> = st.agents.values_mut().filter_map(|a| a.handle.take()).collect();
                (Vec::new(), handles)
            } else {
                st.shutdown = true;
                let backings = std::mem::take(&mut st.backings);
                let handles: Vec<_> = st.agents.values_mut().filter_map(|a| a.handle.take()).collect();
                (backings, handles)
            }
        };
        for b in &backings { b.kill(); }
        self.cond.notify_all();
        for h in handles { let _ = h.join(); }
    }
}

/// The agent thread body: a fresh `Interpreter` (own heap, own globals) on
/// this 512 MiB-stack thread, sharing only the `AgentHost` and the
/// `SharedArrayBuffer` backings. Runs the agent script, then serves
/// broadcasts until `leaving()` or host shutdown.
fn agent_main(host: Arc<AgentHost>, id: u64, script: String) {
    let mut interp = Interpreter::new();
    interp.agent_host = Some(host.clone());
    interp.agent_id = Some(id);
    // Signal "running" before evaluating the script (host contract: start
    // blocks until the agent is running, not until it completes).
    {
        let mut st = host.state.lock().unwrap();
        if let Some(a) = st.agents.get_mut(&id) { a.started = true; }
    }
    host.cond.notify_all();
    if let Ok(program) = crate::frontend::parse_script_only(&script) {
        let _ = interp.run_program_body(&program);
    }
    // Broadcast loop.
    loop {
        let item = {
            let mut st = host.state.lock().unwrap();
            loop {
                if st.shutdown { break None; }
                let done = match st.agents.get(&id) { Some(a) => !a.alive, None => true };
                if done { break None; }
                let popped = match st.agents.get_mut(&id) {
                    Some(a) => a.inbox.pop_front().map(|it| { a.retrieved = true; it }),
                    None => None,
                };
                if let Some(it) = popped { break Some(it); }
                st = host.cond.wait(st).unwrap();
            }
        };
        host.cond.notify_all();
        let Some((backing, val)) = item else { break };
        // Materialize the SharedArrayBuffer in this agent's own heap over
        // the shared backing, then invoke the registered callback.
        let Ok(sab) = interp.make_shared_buffer_from_backing(&backing) else { continue };
        let arg = match val {
            None => Value::Undefined,
            Some(BroadcastValue::Num(n)) => Value::Number(n),
            Some(BroadcastValue::Int(i)) => Value::Int(i),
            Some(BroadcastValue::BigInt(d)) => interp.make_bigint_decimal(&d),
        };
        if let Some(cb) = interp.broadcast_callback.clone() {
            let _ = interp.call(cb, vec![sab, arg]);
            let _ = interp.promise_drain_jobs();
        }
    }
    {
        let mut st = host.state.lock().unwrap();
        if let Some(a) = st.agents.get_mut(&id) { a.alive = false; }
    }
    host.cond.notify_all();
}
