//! Concurrent memoized query engine with single-flight deduplication,
//! automatic nested dependency tracking, and cycle detection.

use std::any::Any;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::{self, ThreadId};

use dashmap::DashMap;
use dashmap::mapref::entry::Entry;
use hi_base::{FastHashMap, FastHashSet, SmallVec};
use hi_hash::Hash;
use parking_lot::{Condvar, Mutex, RwLock};
use rayon::prelude::*;
use thiserror::Error;

use crate::key::{Evidence, Key, QueryResult, evidence_key};
use crate::store::Store;

/// Errors returned by query execution.
#[derive(Debug, Clone, Error)]
pub enum QueryError {
    #[error("query: unknown kind {kind:?}")]
    UnknownKind { kind: String },

    #[error("query: dependency cycle detected involving {kind:?} ({digest})")]
    CycleDetected {
        kind: String,
        digest: Hash,
        chain: Vec<Hash>,
    },

    #[error("query: missing blob {hash}")]
    MissingBlob { hash: Hash },

    #[error("query: store I/O error for {kind:?}: {source}")]
    StoreIo {
        kind: String,
        #[source]
        source: Arc<io::Error>,
    },

    #[error("query: handler {kind:?} failed: {message}")]
    HandlerFailed { kind: String, message: String },

    #[error("query: handler {kind:?} panicked during single-flight execution")]
    HandlerPanicked { kind: String },
}

impl QueryError {
    /// Convenience constructor for domain-level query handler failures.
    pub fn handler(kind: impl Into<String>, message: impl Into<String>) -> Self {
        Self::HandlerFailed {
            kind: kind.into(),
            message: message.into(),
        }
    }
}

/// Type-safe deterministic query handler.
///
/// Any closure `Fn(&Context<'_>, &Key) -> Result<Vec<u8>, QueryError> + Send + Sync + 'static`
/// automatically implements this trait.
pub trait QueryHandler: Send + Sync + 'static {
    fn compute(&self, ctx: &Context<'_>, key: &Key) -> std::result::Result<Vec<u8>, QueryError>;
}

impl<F> QueryHandler for F
where
    F: Fn(&Context<'_>, &Key) -> std::result::Result<Vec<u8>, QueryError> + Send + Sync + 'static,
{
    #[inline]
    fn compute(&self, ctx: &Context<'_>, key: &Key) -> std::result::Result<Vec<u8>, QueryError> {
        self(ctx, key)
    }
}

/// Execution context passed to a query handler.
///
/// All blob reads (`read`) and nested query invocations (`run` / `run_env`) are
/// automatically recorded into the enclosing query's [`Evidence::deps`].
pub struct Context<'a> {
    engine: &'a Engine,
    env: Option<&'a dyn Any>,
}

impl<'a> Context<'a> {
    /// Returns the engine running this query.
    #[inline]
    #[must_use]
    pub fn engine(&self) -> &'a Engine {
        self.engine
    }

    /// Returns the content store backing this query.
    #[inline]
    #[must_use]
    pub fn store(&self) -> &'a Store {
        &self.engine.store
    }

    /// Returns the raw environment passed to [`Engine::run_env`], if any.
    #[inline]
    #[must_use]
    pub fn env_any(&self) -> Option<&'a dyn Any> {
        self.env
    }

    /// Downcasts the caller-supplied environment to `&T`, if present and matching.
    #[inline]
    #[must_use]
    pub fn env<T: 'static>(&self) -> Option<&'a T> {
        self.env.and_then(|e| e.downcast_ref::<T>())
    }

    /// Reads a blob from the store and records `h` as a dependency of the current query.
    pub fn read(&self, h: Hash) -> std::result::Result<Arc<[u8]>, QueryError> {
        let data = self
            .engine
            .store
            .get(h)
            .ok_or(QueryError::MissingBlob { hash: h })?;
        record_active_dep(self.engine.id, h);
        Ok(data)
    }

    /// Explicitly records a content dependency hash on the currently active query.
    #[inline]
    pub fn record_dep(&self, h: Hash) {
        record_active_dep(self.engine.id, h);
    }

    /// Invokes a nested child query on the same engine, automatically recording the
    /// child query's digest in the parent's [`Evidence::deps`].
    #[inline]
    pub fn run(&self, key: &Key) -> std::result::Result<QueryResult, QueryError> {
        self.engine.run(key)
    }

    /// Invokes a nested child query with a caller environment.
    #[inline]
    pub fn run_env(
        &self,
        key: &Key,
        env: &dyn Any,
    ) -> std::result::Result<QueryResult, QueryError> {
        self.engine.run_env(key, env)
    }
}

/// Number of dependencies stored inline on the thread-local stack frame before spilling.
const INLINE_DEPS: usize = 4;

struct ActiveFrame {
    engine_id: u64,
    query_hash: Hash,
    inline: SmallVec<[Hash; INLINE_DEPS]>,
    extra: Option<FastHashSet<Hash>>,
}

impl ActiveFrame {
    #[inline]
    fn new(engine_id: u64, query_hash: Hash) -> Self {
        Self {
            engine_id,
            query_hash,
            inline: SmallVec::new(),
            extra: None,
        }
    }

    #[inline]
    fn record_dep(&mut self, h: Hash) {
        if self.inline.contains(&h) {
            return;
        }
        if self.inline.len() < INLINE_DEPS {
            self.inline.push(h);
        } else {
            self.extra.get_or_insert_with(FastHashSet::default).insert(h);
        }
    }

    fn into_sorted_deps(self) -> Vec<Hash> {
        let extra_len = self.extra.as_ref().map_or(0, FastHashSet::len);
        let mut deps = Vec::with_capacity(self.inline.len() + extra_len);
        deps.extend_from_slice(&self.inline);
        if let Some(extra) = self.extra {
            deps.extend(extra);
        }
        deps.sort_unstable();
        deps.dedup();
        deps
    }
}

thread_local! {
    static ACTIVE_STACK: RefCell<Vec<ActiveFrame>> = const { RefCell::new(Vec::new()) };
    /// Ancestor query keys propagated from a parent thread into Rayon child tasks
    /// spawned by [`Engine::run_many`], preventing cross-thread cycle deadlocks.
    static INHERITED_STACK: RefCell<Vec<(u64, Arc<[Hash]>)>> = const { RefCell::new(Vec::new()) };
}

/// Snapshots all active ancestor query hashes for `engine_id` on the current thread
/// (combining any already-inherited ancestors with local [`ACTIVE_STACK`] frames).
fn snapshot_active_ancestors(engine_id: u64) -> Arc<[Hash]> {
    let mut ancestors = Vec::new();
    INHERITED_STACK.with(|inh| {
        let stack = inh.borrow();
        if let Some((_, latest)) = stack.iter().rev().find(|(eid, _)| *eid == engine_id) {
            ancestors.extend_from_slice(latest);
        }
    });
    ACTIVE_STACK.with(|stack| {
        for frame in stack.borrow().iter() {
            if frame.engine_id == engine_id && !ancestors.contains(&frame.query_hash) {
                ancestors.push(frame.query_hash);
            }
        }
    });
    Arc::from(ancestors)
}

/// RAII guard pushing inherited ancestor keys onto [`INHERITED_STACK`] for the
/// duration of a Rayon task spawned by [`Engine::run_many`].
struct InheritedAncestorsGuard {
    pushed: bool,
}

impl InheritedAncestorsGuard {
    fn push(engine_id: u64, ancestors: &Arc<[Hash]>) -> Self {
        if ancestors.is_empty() {
            return Self { pushed: false };
        }
        INHERITED_STACK.with(|inh| {
            inh.borrow_mut().push((engine_id, Arc::clone(ancestors)));
        });
        Self { pushed: true }
    }
}

impl Drop for InheritedAncestorsGuard {
    fn drop(&mut self) {
        if self.pushed {
            INHERITED_STACK.with(|inh| {
                let _ = inh.borrow_mut().pop();
            });
        }
    }
}

/// Checks whether `qh` is already active on this thread (or inherited from a blocked
/// parent thread running [`Engine::run_many`]) for `engine_id`.
/// Returns the cycle chain `[..., qh, ..., qh]` if a cycle is detected.
fn detect_local_cycle(engine_id: u64, qh: Hash) -> Option<Vec<Hash>> {
    let local = ACTIVE_STACK.with(|stack| {
        let frames = stack.borrow();
        let start = frames
            .iter()
            .position(|f| f.engine_id == engine_id && f.query_hash == qh)?;
        let mut chain: Vec<Hash> = frames[start..]
            .iter()
            .filter(|f| f.engine_id == engine_id)
            .map(|f| f.query_hash)
            .collect();
        chain.push(qh);
        Some(chain)
    });
    if local.is_some() {
        return local;
    }

    INHERITED_STACK.with(|inh| {
        let stack = inh.borrow();
        let (_, latest) = stack.iter().rev().find(|(eid, _)| *eid == engine_id)?;
        let start = latest.iter().position(|&h| h == qh)?;
        let mut chain: Vec<Hash> = latest[start..].to_vec();
        ACTIVE_STACK.with(|active| {
            for frame in active.borrow().iter() {
                if frame.engine_id == engine_id && !chain.contains(&frame.query_hash) {
                    chain.push(frame.query_hash);
                }
            }
        });
        chain.push(qh);
        Some(chain)
    })
}

/// Records `dep` into the innermost active query frame on this thread belonging to `engine_id`.
#[inline]
fn record_active_dep(engine_id: u64, dep: Hash) {
    ACTIVE_STACK.with(|stack| {
        let mut frames = stack.borrow_mut();
        if let Some(top) = frames.last_mut()
            && top.engine_id == engine_id
        {
            top.record_dep(dep);
        }
    });
}

/// RAII guard pushing an [`ActiveFrame`] onto the thread-local stack and popping it
/// on normal completion or panic unwind.
struct ActiveFrameGuard {
    popped: bool,
}

impl ActiveFrameGuard {
    fn push(engine_id: u64, query_hash: Hash) -> Self {
        ACTIVE_STACK.with(|stack| {
            stack
                .borrow_mut()
                .push(ActiveFrame::new(engine_id, query_hash));
        });
        Self { popped: false }
    }

    fn finish(mut self) -> Vec<Hash> {
        self.popped = true;
        ACTIVE_STACK.with(|stack| {
            stack
                .borrow_mut()
                .pop()
                .expect("active query frame balanced")
                .into_sorted_deps()
        })
    }
}

impl Drop for ActiveFrameGuard {
    fn drop(&mut self) {
        if !self.popped {
            ACTIVE_STACK.with(|stack| {
                let _ = stack.borrow_mut().pop();
            });
        }
    }
}

enum FlightOutcome {
    InProgress,
    Done(std::result::Result<QueryResult, QueryError>),
    Panicked,
}

struct Flight {
    owner: ThreadId,
    state: Mutex<FlightOutcome>,
    cvar: Condvar,
}

impl Flight {
    fn new(owner: ThreadId) -> Self {
        Self {
            owner,
            state: Mutex::new(FlightOutcome::InProgress),
            cvar: Condvar::new(),
        }
    }

    fn complete(&self, outcome: std::result::Result<QueryResult, QueryError>) {
        let mut guard = self.state.lock();
        *guard = FlightOutcome::Done(outcome);
        self.cvar.notify_all();
    }

    fn mark_panicked(&self) {
        let mut guard = self.state.lock();
        *guard = FlightOutcome::Panicked;
        self.cvar.notify_all();
    }

    fn wait(&self, kind: &str) -> std::result::Result<QueryResult, QueryError> {
        let mut guard = self.state.lock();
        while matches!(*guard, FlightOutcome::InProgress) {
            self.cvar.wait(&mut guard);
        }
        match &*guard {
            FlightOutcome::Done(res) => res.clone(),
            FlightOutcome::Panicked => Err(QueryError::HandlerPanicked {
                kind: kind.to_owned(),
            }),
            FlightOutcome::InProgress => unreachable!(),
        }
    }
}

/// RAII guard guaranteeing that a leader's in-flight entry is always resolved and
/// removed from `Engine::flights`, even if the handler panics.
struct FlightGuard<'a> {
    engine: &'a Engine,
    qh: Hash,
    flight: Arc<Flight>,
    finished: bool,
}

impl<'a> FlightGuard<'a> {
    fn new(engine: &'a Engine, qh: Hash, flight: Arc<Flight>) -> Self {
        Self {
            engine,
            qh,
            flight,
            finished: false,
        }
    }

    fn complete(mut self, outcome: std::result::Result<QueryResult, QueryError>) {
        self.finished = true;
        self.flight.complete(outcome);
        self.engine.flights.remove(&self.qh);
    }
}

impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.flight.mark_panicked();
            self.engine.flights.remove(&self.qh);
        }
    }
}

/// RAII guard registering and unregistering a thread-wait edge for cross-thread
/// cycle detection.
struct WaitEdgeGuard<'a> {
    wait_for: &'a Mutex<FastHashMap<ThreadId, (ThreadId, Hash)>>,
    waiter: ThreadId,
}

impl Drop for WaitEdgeGuard<'_> {
    fn drop(&mut self) {
        self.wait_for.lock().remove(&self.waiter);
    }
}

static NEXT_ENGINE_ID: AtomicU64 = AtomicU64::new(1);

/// Memoized, thread-safe, single-flight query execution engine.
pub struct Engine {
    id: u64,
    store: Arc<Store>,
    handlers: RwLock<FastHashMap<String, Arc<dyn QueryHandler>>>,
    cache: DashMap<Hash, QueryResult>,
    max_memory_entries: Option<usize>,
    cache_order: Mutex<VecDeque<Hash>>,
    flights: DashMap<Hash, Arc<Flight>>,
    /// Wait-for edges (`waiter_tid -> (leader_tid, target_qh)`) used to break
    /// cross-thread mutual recursion cycles cleanly instead of deadlocking.
    wait_for: Mutex<FastHashMap<ThreadId, (ThreadId, Hash)>>,
    computed: AtomicU64,
}

impl Engine {
    /// Creates a new query engine backed by `store`.
    #[must_use]
    pub fn new(store: Arc<Store>) -> Self {
        Self {
            id: NEXT_ENGINE_ID.fetch_add(1, Ordering::Relaxed),
            store,
            handlers: RwLock::new(FastHashMap::default()),
            cache: DashMap::new(),
            max_memory_entries: None,
            cache_order: Mutex::new(VecDeque::new()),
            flights: DashMap::new(),
            wait_for: Mutex::new(FastHashMap::default()),
            computed: AtomicU64::new(0),
        }
    }

    /// Configures a maximum in-memory query result cache capacity using FIFO
    /// eviction. Unbounded by default.
    #[must_use]
    pub fn with_max_memory_entries(mut self, max_entries: usize) -> Self {
        self.max_memory_entries = Some(max_entries);
        self
    }

    /// Returns the number of query results currently resident in the engine's
    /// in-memory cache.
    #[inline]
    #[must_use]
    pub fn cached_entry_count(&self) -> usize {
        self.cache.len()
    }

    fn insert_cache(&self, qh: Hash, result: QueryResult) {
        let Some(cap) = self.max_memory_entries else {
            self.cache.insert(qh, result);
            return;
        };
        if cap == 0 {
            return;
        }
        let mut order = self.cache_order.lock();
        let existed = self.cache.insert(qh, result).is_some();
        if !existed {
            while order.len() >= cap {
                if let Some(victim) = order.pop_front() {
                    self.cache.remove(&victim);
                } else {
                    break;
                }
            }
            order.push_back(qh);
        }
    }

    /// Registers a closure query handler for `kind` with full HRTB argument inference.
    ///
    /// # Panics
    ///
    /// Panics if a handler is already registered under `kind`.
    pub fn register<F>(&self, kind: impl Into<String>, handler: F)
    where
        F: Fn(&Context<'_>, &Key) -> std::result::Result<Vec<u8>, QueryError>
            + Send
            + Sync
            + 'static,
    {
        self.register_handler(kind, handler);
    }

    /// Registers a [`QueryHandler`] implementation for `kind`.
    ///
    /// # Panics
    ///
    /// Panics if a handler is already registered under `kind`.
    pub fn register_handler<H: QueryHandler>(&self, kind: impl Into<String>, handler: H) {
        let kind = kind.into();
        let mut handlers = self.handlers.write();
        assert!(
            !handlers.contains_key(&kind),
            "query: duplicate registration of {kind:?}"
        );
        handlers.insert(kind, Arc::new(handler));
    }

    /// Reports whether a handler is registered for `kind`.
    #[inline]
    #[must_use]
    pub fn has_handler(&self, kind: &str) -> bool {
        self.handlers.read().contains_key(kind)
    }

    /// Returns the underlying content-addressed store.
    #[inline]
    #[must_use]
    pub fn store(&self) -> &Arc<Store> {
        &self.store
    }

    /// Returns the number of queries actually computed by this engine
    /// (excluding in-memory cache hits, disk store hits, and single-flight followers).
    #[inline]
    #[must_use]
    pub fn computed(&self) -> u64 {
        self.computed.load(Ordering::Acquire)
    }

    /// Computes or retrieves the memoized result for `key`.
    #[inline]
    pub fn run(&self, key: &Key) -> std::result::Result<QueryResult, QueryError> {
        self.run_inner(key, None)
    }

    /// Computes or retrieves the memoized result for `key`, supplying `env` to
    /// [`Context::env`] if computation runs.
    #[inline]
    pub fn run_env(
        &self,
        key: &Key,
        env: &dyn Any,
    ) -> std::result::Result<QueryResult, QueryError> {
        self.run_inner(key, Some(env))
    }

    /// Executes a batch of queries in parallel on the Rayon thread pool, sharing
    /// single-flight deduplication, propagating active ancestor keys for cross-thread
    /// cycle detection, and recording each key as a dependency if invoked inside an
    /// active parent query.
    pub fn run_many(&self, keys: &[Key]) -> std::result::Result<Vec<QueryResult>, QueryError> {
        let ancestors = snapshot_active_ancestors(self.id);
        let results: std::result::Result<Vec<QueryResult>, QueryError> = keys
            .par_iter()
            .map(|key| {
                let _inh = InheritedAncestorsGuard::push(self.id, &ancestors);
                self.run(key)
            })
            .collect();
        let results = results?;
        for key in keys {
            record_active_dep(self.id, key.digest());
        }
        Ok(results)
    }

    fn run_inner(
        &self,
        key: &Key,
        env: Option<&dyn Any>,
    ) -> std::result::Result<QueryResult, QueryError> {
        let handler = {
            let handlers = self.handlers.read();
            handlers.get(&key.kind).cloned()
        }
        .ok_or_else(|| QueryError::UnknownKind {
            kind: key.kind.clone(),
        })?;

        let qh = key.digest();

        // 1. Check thread-local active stack BEFORE cache/flights so self-recursion
        //    and indirect cycles fail immediately instead of deadlocking on a flight.
        if let Some(chain) = detect_local_cycle(self.id, qh) {
            return Err(QueryError::CycleDetected {
                kind: key.kind.clone(),
                digest: qh,
                chain,
            });
        }

        // 2. Fast path: in-memory memoization hit.
        if let Some(cached) = self.cache.get(&qh) {
            let res = cached.value().clone();
            record_active_dep(self.id, qh);
            return Ok(res);
        }

        // 3. Single-flight claim via DashMap::entry: exactly one leader computes `qh`
        //    while concurrent followers wait on the leader's Condvar.
        let current_tid = thread::current().id();
        let role = match self.flights.entry(qh) {
            Entry::Occupied(occ) => FlightRole::Follower(Arc::clone(occ.get())),
            Entry::Vacant(vac) => {
                let flight = Arc::new(Flight::new(current_tid));
                vac.insert(Arc::clone(&flight));
                FlightRole::Leader(flight)
            }
        };

        let result = match role {
            FlightRole::Follower(flight) => self.wait_for_flight(key, qh, current_tid, &flight),
            FlightRole::Leader(flight) => self.execute_leader(key, qh, &handler, env, flight),
        }?;

        record_active_dep(self.id, qh);
        Ok(result)
    }

    fn wait_for_flight(
        &self,
        key: &Key,
        qh: Hash,
        current_tid: ThreadId,
        flight: &Flight,
    ) -> std::result::Result<QueryResult, QueryError> {
        // Check for cross-thread mutual-recursion cycles before blocking on `flight`.
        let _wait_guard = {
            let mut wait_for = self.wait_for.lock();
            let mut cursor = flight.owner;
            let mut chain = vec![qh];
            while let Some(&(next_owner, edge_qh)) = wait_for.get(&cursor) {
                chain.push(edge_qh);
                if next_owner == current_tid {
                    chain.push(qh);
                    return Err(QueryError::CycleDetected {
                        kind: key.kind.clone(),
                        digest: qh,
                        chain,
                    });
                }
                cursor = next_owner;
            }
            wait_for.insert(current_tid, (flight.owner, qh));
            WaitEdgeGuard {
                wait_for: &self.wait_for,
                waiter: current_tid,
            }
        };

        flight.wait(&key.kind)
    }

    fn execute_leader(
        &self,
        key: &Key,
        qh: Hash,
        handler: &Arc<dyn QueryHandler>,
        env: Option<&dyn Any>,
        flight: Arc<Flight>,
    ) -> std::result::Result<QueryResult, QueryError> {
        let guard = FlightGuard::new(self, qh, flight);

        // Re-check in-memory cache in case a previous flight finished right before
        // we claimed leadership.
        if let Some(cached) = self.cache.get(&qh) {
            let res = cached.value().clone();
            guard.complete(Ok(res.clone()));
            return Ok(res);
        }

        // Check persistent content-addressed store for a verified result from an earlier run.
        if let Some(loaded) = self.load_from_store(qh) {
            self.insert_cache(qh, loaded.clone());
            guard.complete(Ok(loaded.clone()));
            return Ok(loaded);
        }

        // Compute the query while recording blob & child-query dependencies.
        let frame_guard = ActiveFrameGuard::push(self.id, qh);
        let ctx = Context { engine: self, env };
        let value = match handler.compute(&ctx, key) {
            Ok(v) => v,
            Err(err) => {
                drop(frame_guard);
                guard.complete(Err(err.clone()));
                return Err(err);
            }
        };
        let deps = frame_guard.finish();

        // Persist value blob, dependency evidence blob + ref, and finally query ref
        // (committing `qh -> vh` last so concurrent readers only observe complete entries).
        let vh = match self.store.put(&value) {
            Ok(h) => h,
            Err(err) => {
                let qerr = QueryError::StoreIo {
                    kind: key.kind.clone(),
                    source: Arc::new(err),
                };
                guard.complete(Err(qerr.clone()));
                return Err(qerr);
            }
        };

        let mut dep_bytes = Vec::with_capacity(deps.len() * 32);
        for dep in &deps {
            dep_bytes.extend_from_slice(dep.as_bytes());
        }

        let commit_res = self
            .store
            .put(&dep_bytes)
            .and_then(|eh| self.store.set_ref(evidence_key(qh), eh))
            .and_then(|()| self.store.set_ref(qh, vh));

        if let Err(err) = commit_res {
            let qerr = QueryError::StoreIo {
                kind: key.kind.clone(),
                source: Arc::new(err),
            };
            guard.complete(Err(qerr.clone()));
            return Err(qerr);
        }

        let result = QueryResult {
            value,
            evidence: Evidence { hash: vh, deps },
        };

        self.computed.fetch_add(1, Ordering::Release);
        self.insert_cache(qh, result.clone());
        guard.complete(Ok(result.clone()));
        Ok(result)
    }

    /// Loads a previously persisted result and its verified dependency evidence from the store.
    ///
    /// A missing or corrupted evidence ref or evidence blob is treated as a cache miss
    /// so the engine recomputes and repairs the entry rather than silently returning
    /// empty dependencies.
    fn load_from_store(&self, qh: Hash) -> Option<QueryResult> {
        let vh = self.store.get_ref(qh)?;
        let value = self.store.get(vh)?;

        let eh = self.store.get_ref(evidence_key(qh))?;
        let dep_bytes = self.store.get(eh)?;
        let (chunks, rem) = dep_bytes.as_chunks::<32>();
        if !rem.is_empty() {
            return None;
        }
        let mut deps = Vec::with_capacity(chunks.len());
        for &chunk in chunks {
            deps.push(Hash(chunk));
        }

        Some(QueryResult {
            value: value.to_vec(),
            evidence: Evidence { hash: vh, deps },
        })
    }
}

enum FlightRole {
    Leader(Arc<Flight>),
    Follower(Arc<Flight>),
}
