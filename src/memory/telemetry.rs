use crate::core::{Result, ZoeError};
use crate::hardware::windows;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::watch;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryPressure {
    Normal,
    Moderate,
    High,
    Critical,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemMemorySnapshot {
    pub total_physical: u64,
    pub available_physical: u64,
    pub system_commit_limit_bytes: u64,
    pub system_commit_total_bytes: u64,
    pub system_commit_available_bytes: u64,
    pub page_size_bytes: u64,
    pub commit_telemetry_valid: bool,
    pub memory_load_percent: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessMemorySnapshot {
    pub working_set: u64,
    pub private_usage: u64,
    pub page_fault_count: u64,
    pub read_bytes: u64,
    pub write_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeMemoryBudget {
    pub safety_reserve_bytes: u64,
    pub commit_reserve_bytes: u64,
    pub process_private_headroom_bytes: Option<u64>,
    pub weight_budget_bytes: u64,
    pub prefetch_budget_bytes: u64,
    pub kv_budget_bytes: u64,
    pub scratch_budget_bytes: u64,
    pub total_growth_budget_bytes: u64,
    pub commit_protection_available: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryPolicy {
    pub safety_reserve_bytes: u64,
    pub commit_reserve_bytes: u64,
    pub physical_growth_cap_bytes: u64,
    pub commit_growth_cap_bytes: u64,
    pub total_growth_cap_bytes: u64,
    pub process_private_ceiling_bytes: Option<u64>,
    pub weight_share: f64,
    pub prefetch_share: f64,
    pub kv_share: f64,
    pub scratch_share: f64,
    pub moderate_entry: f64,
    pub high_entry: f64,
    pub critical_entry: f64,
    pub leave_critical: f64,
    pub leave_high: f64,
    pub leave_moderate: f64,
    pub consecutive_samples: u32,
}

impl MemoryPolicy {
    pub fn from_total_physical(total_physical: u64) -> Self {
        let safety = (total_physical as f64 * 0.15).ceil() as u64;
        let safety_reserve = safety.max(512 * 1024 * 1024);
        Self {
            safety_reserve_bytes: safety_reserve,
            commit_reserve_bytes: 512 * 1024 * 1024,
            physical_growth_cap_bytes: u64::MAX,
            commit_growth_cap_bytes: u64::MAX,
            total_growth_cap_bytes: u64::MAX,
            process_private_ceiling_bytes: None,
            weight_share: 0.5,
            prefetch_share: 0.15,
            kv_share: 0.25,
            scratch_share: 0.1,
            moderate_entry: 0.15,
            high_entry: 0.08,
            critical_entry: 0.02,
            leave_critical: 0.07,
            leave_high: 0.13,
            leave_moderate: 0.20,
            consecutive_samples: 3,
        }
    }
}

pub trait MemorySource: Send + Sync {
    fn system(&self) -> Result<SystemMemorySnapshot>;
    fn process(&self) -> Result<ProcessMemorySnapshot>;
}

#[derive(Clone)]
pub struct WindowsMemorySource;

impl MemorySource for WindowsMemorySource {
    fn system(&self) -> Result<SystemMemorySnapshot> {
        collect_system_memory()
    }
    fn process(&self) -> Result<ProcessMemorySnapshot> {
        collect_process_memory()
    }
}

#[derive(Clone)]
pub struct SyntheticMemorySource {
    pub system: SystemMemorySnapshot,
    pub process: ProcessMemorySnapshot,
}

impl MemorySource for SyntheticMemorySource {
    fn system(&self) -> Result<SystemMemorySnapshot> {
        Ok(self.system.clone())
    }
    fn process(&self) -> Result<ProcessMemorySnapshot> {
        Ok(self.process.clone())
    }
}

pub fn collect_system_memory() -> Result<SystemMemorySnapshot> {
    let m = windows::query_win32_memory()
        .ok_or_else(|| ZoeError::HardwareDetectionFailed("GlobalMemoryStatusEx failed".into()))?;
    let pi = windows::query_win32_performance_info();
    let (commit_limit, commit_total, page_size, valid) = match pi {
        Some(p) => {
            let ps = p.page_size as u64;
            let limit = (p.commit_limit_pages as u64).saturating_mul(ps);
            let total = (p.commit_total_pages as u64).saturating_mul(ps);
            (limit, total, ps, true)
        }
        None => (0, 0, 4096, false),
    };
    let commit_available = if valid {
        commit_limit.saturating_sub(commit_total)
    } else {
        0
    };
    Ok(SystemMemorySnapshot {
        total_physical: m.total_phys_bytes,
        available_physical: m.avail_phys_bytes,
        system_commit_limit_bytes: commit_limit,
        system_commit_total_bytes: commit_total,
        system_commit_available_bytes: commit_available,
        page_size_bytes: page_size,
        commit_telemetry_valid: valid,
        memory_load_percent: m.memory_load_percent,
    })
}

pub fn collect_process_memory() -> Result<ProcessMemorySnapshot> {
    let pm = windows::query_win32_process_memory()
        .ok_or_else(|| ZoeError::HardwareDetectionFailed("GetProcessMemoryInfo failed".into()))?;
    let io = windows::query_win32_process_io();
    Ok(ProcessMemorySnapshot {
        working_set: pm.working_set_size as u64,
        private_usage: pm.private_usage as u64,
        page_fault_count: pm.page_fault_count as u64,
        read_bytes: io.map(|i| i.read_transfer_count).unwrap_or(0),
        write_bytes: io.map(|i| i.write_transfer_count).unwrap_or(0),
    })
}

pub fn calculate_runtime_budget(
    system: &SystemMemorySnapshot,
    process: &ProcessMemorySnapshot,
    policy: &MemoryPolicy,
) -> Result<RuntimeMemoryBudget> {
    let safety_reserve = policy.safety_reserve_bytes;
    let commit_reserve = if system.commit_telemetry_valid {
        policy.commit_reserve_bytes.max(512 * 1024 * 1024)
    } else {
        policy.commit_reserve_bytes
    };

    let physical_headroom = system.available_physical.saturating_sub(safety_reserve);
    let physical_headroom = physical_headroom.min(policy.physical_growth_cap_bytes);

    let (commit_headroom, commit_available_flag) = if system.commit_telemetry_valid {
        let ch = system
            .system_commit_available_bytes
            .saturating_sub(commit_reserve);
        (Some(ch.min(policy.commit_growth_cap_bytes)), true)
    } else {
        (None, false)
    };

    let mut total_growth = physical_headroom;
    if let Some(ch) = commit_headroom {
        total_growth = total_growth.min(ch);
    }
    total_growth = total_growth.min(policy.total_growth_cap_bytes);

    let process_private_headroom = policy
        .process_private_ceiling_bytes
        .map(|ceil| ceil.saturating_sub(process.private_usage));
    if let Some(ph) = process_private_headroom {
        total_growth = total_growth.min(ph);
    }

    let weight = (total_growth as f64 * policy.weight_share) as u64;
    let prefetch = (total_growth as f64 * policy.prefetch_share) as u64;
    let kv = (total_growth as f64 * policy.kv_share) as u64;
    let scratch = (total_growth as f64 * policy.scratch_share) as u64;

    Ok(RuntimeMemoryBudget {
        safety_reserve_bytes: safety_reserve,
        commit_reserve_bytes: commit_reserve,
        process_private_headroom_bytes: process_private_headroom,
        weight_budget_bytes: weight,
        prefetch_budget_bytes: prefetch,
        kv_budget_bytes: kv,
        scratch_budget_bytes: scratch,
        total_growth_budget_bytes: total_growth,
        commit_protection_available: commit_available_flag,
    })
}

pub struct MemoryPressureTracker {
    state: MemoryPressure,
    calmer_count: u32,
    policy: MemoryPolicy,
}

impl MemoryPressureTracker {
    pub fn new(policy: MemoryPolicy) -> Self {
        Self {
            state: MemoryPressure::Normal,
            calmer_count: 0,
            policy,
        }
    }

    pub fn update(
        &mut self,
        system: &SystemMemorySnapshot,
        process: &ProcessMemorySnapshot,
        policy: &MemoryPolicy,
    ) -> MemoryPressure {
        self.policy = policy.clone();
        let _ = process;
        let safe_ratio = if system.commit_telemetry_valid && system.system_commit_limit_bytes > 0 {
            let phys_ratio = if system.total_physical > 0 {
                system
                    .available_physical
                    .saturating_sub(policy.safety_reserve_bytes) as f64
                    / system.total_physical as f64
            } else {
                0.0
            };
            let commit_ratio = if system.system_commit_limit_bytes > 0 {
                system
                    .system_commit_available_bytes
                    .saturating_sub(policy.commit_reserve_bytes) as f64
                    / system.system_commit_limit_bytes as f64
            } else {
                0.0
            };
            phys_ratio.min(commit_ratio)
        } else if system.total_physical > 0 {
            system
                .available_physical
                .saturating_sub(policy.safety_reserve_bytes) as f64
                / system.total_physical as f64
        } else {
            0.0
        };

        // entry checks (immediate escalation)
        let entry_state = if safe_ratio < policy.critical_entry {
            MemoryPressure::Critical
        } else if safe_ratio < policy.high_entry {
            MemoryPressure::High
        } else if safe_ratio < policy.moderate_entry {
            MemoryPressure::Moderate
        } else {
            MemoryPressure::Normal
        };

        // escalation immediate if worse
        let rank = |s: MemoryPressure| match s {
            MemoryPressure::Normal => 0,
            MemoryPressure::Moderate => 1,
            MemoryPressure::High => 2,
            MemoryPressure::Critical => 3,
        };

        if rank(entry_state) > rank(self.state) {
            self.state = entry_state;
            self.calmer_count = 0;
            return self.state;
        }

        // de-escalation with hysteresis
        let (threshold, next) = match self.state {
            MemoryPressure::Critical => (policy.leave_critical, MemoryPressure::High),
            MemoryPressure::High => (policy.leave_high, MemoryPressure::Moderate),
            MemoryPressure::Moderate => (policy.leave_moderate, MemoryPressure::Normal),
            MemoryPressure::Normal => return MemoryPressure::Normal,
        };

        if safe_ratio >= threshold {
            self.calmer_count += 1;
            if self.calmer_count >= policy.consecutive_samples {
                self.state = next;
                self.calmer_count = 0;
            }
        } else {
            self.calmer_count = 0;
        }

        self.state
    }

    pub fn state(&self) -> MemoryPressure {
        self.state
    }
}

#[allow(clippy::type_complexity)]
pub struct PressureListenerBus {
    listeners: Arc<Mutex<Vec<Arc<dyn Fn(MemoryPressure) + Send + Sync>>>>,
}

impl Default for PressureListenerBus {
    fn default() -> Self {
        Self {
            listeners: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl PressureListenerBus {
    pub fn subscribe(&self, f: Arc<dyn Fn(MemoryPressure) + Send + Sync>) {
        if let Ok(mut g) = self.listeners.lock() {
            g.push(f);
        }
    }
    pub fn notify(&self, p: MemoryPressure) {
        if let Ok(g) = self.listeners.lock() {
            for f in g.iter() {
                f(p);
            }
        }
    }
}

/// A single, coherent observation of the runtime memory state.
///
/// Physical availability, commit telemetry, the process counters and the
/// derived budget are sampled together so consumers never mix values from
/// different points in time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeMemorySnapshot {
    pub system: SystemMemorySnapshot,
    pub process: ProcessMemorySnapshot,
    pub budget: RuntimeMemoryBudget,
    pub pressure: MemoryPressure,
    pub sampled_at_epoch_ms: u64,
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Owns the sampling loop state and publishes each coherent snapshot to all
/// consumers through a `tokio::sync::watch` channel.
///
/// The service is the single place that decides the current pressure level.
/// The UI, the API, the memory manager and the native backend all consume the
/// same snapshot; none of them re-derive pressure independently.
pub struct MemoryTelemetryService {
    source: Arc<dyn MemorySource>,
    policy: MemoryPolicy,
    tracker: Mutex<MemoryPressureTracker>,
    sender: watch::Sender<Option<RuntimeMemorySnapshot>>,
    listeners: PressureListenerBus,
    last_error: Mutex<Option<String>>,
}

impl MemoryTelemetryService {
    pub fn new(source: Arc<dyn MemorySource>, policy: MemoryPolicy) -> Self {
        let (sender, _receiver) = watch::channel(None);
        Self {
            source,
            tracker: Mutex::new(MemoryPressureTracker::new(policy.clone())),
            policy,
            sender,
            listeners: PressureListenerBus::default(),
            last_error: Mutex::new(None),
        }
    }

    /// Build a service backed by the real Windows telemetry APIs.
    pub fn windows() -> Self {
        let total = collect_system_memory()
            .map(|s| s.total_physical)
            .unwrap_or(6 * 1024 * 1024 * 1024);
        Self::new(
            Arc::new(WindowsMemorySource),
            MemoryPolicy::from_total_physical(total),
        )
    }

    pub fn policy(&self) -> &MemoryPolicy {
        &self.policy
    }

    pub fn set_policy(&mut self, policy: MemoryPolicy) {
        self.policy = policy.clone();
        if let Ok(mut tracker) = self.tracker.lock() {
            *tracker = MemoryPressureTracker::new(policy);
        }
    }

    /// Sample the operating system and publish a new snapshot.
    ///
    /// Returns the snapshot on success. On failure the previous snapshot is
    /// retained and the error is recorded; consumers can distinguish a stale
    /// observation from a fabricated one because `sampled_at_epoch_ms` does not
    /// advance.
    pub fn sample(&self) -> Result<RuntimeMemorySnapshot> {
        let system = match self.source.system() {
            Ok(s) => s,
            Err(e) => {
                self.record_error(&e);
                return Err(e);
            }
        };
        let process = match self.source.process() {
            Ok(p) => p,
            Err(e) => {
                self.record_error(&e);
                return Err(e);
            }
        };
        let budget = calculate_runtime_budget(&system, &process, &self.policy)?;

        let previous = {
            let mut tracker = self
                .tracker
                .lock()
                .map_err(|_| ZoeError::Validation("memory pressure tracker poisoned".into()))?;
            let previous = tracker.state();
            let current = tracker.update(&system, &process, &self.policy);
            (previous, current)
        };

        let snapshot = RuntimeMemorySnapshot {
            system,
            process,
            budget,
            pressure: previous.1,
            sampled_at_epoch_ms: now_epoch_ms(),
        };

        if previous.0 != previous.1 {
            self.listeners.notify(previous.1);
        }
        let _ = self.sender.send_replace(Some(snapshot.clone()));
        if let Ok(mut err) = self.last_error.lock() {
            *err = None;
        }
        Ok(snapshot)
    }

    pub fn latest(&self) -> Option<RuntimeMemorySnapshot> {
        self.sender.borrow().clone()
    }

    pub fn subscribe(&self) -> watch::Receiver<Option<RuntimeMemorySnapshot>> {
        self.sender.subscribe()
    }

    pub fn subscribe_pressure(&self, f: Arc<dyn Fn(MemoryPressure) + Send + Sync>) {
        self.listeners.subscribe(f);
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|g| g.clone())
    }

    fn record_error(&self, error: &ZoeError) {
        if let Ok(mut slot) = self.last_error.lock() {
            *slot = Some(error.to_string());
        }
    }
}
