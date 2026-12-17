//! Phase 7 feasibility engine: audio-callback emulator (MPM on the audio side), one ort
//! SwiftF0 worker, and the budget governor on the Godot main thread.
//! Design: python_bench/results/results_phase7_engine/PHASE7_DESIGN.md (fixed before this code).

use godot::classes::{Engine, INode, Node, Os, ProjectSettings};
use godot::prelude::*;
use ort::session::Session;
use ort::value::Tensor;
use rtrb::{Consumer, Producer, RingBuffer};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------- constants (Python grid)
const SR: f64 = 44_100.0;
const HOP: usize = 384;
const DSP_WIN: usize = 1024;
const AI_WIN: usize = 5645; // round(44100 * 0.128)
const AI_FRAME_OFFSET_S: f64 = 0.064; // SwiftF0 frame [-4] of 8 = frame index 4 at 16 ms/frame
const AI_FRAME_INDEX: usize = 4;
const FMIN: f64 = 70.0;
const FMAX: f64 = 1200.0;
const FRAME_MS: f64 = 1000.0 / 30.0;
const DEADLINE_S: f64 = 0.100;
const C_INIT_MS: f64 = 1.9018;
const SILENCE_PEAK: f32 = 1e-3;
const AI_HIST: usize = 1 << 18; // worker audio history (5.9 s)

// ---------------------------------------------------------------- Windows FFI (no extra crates)
#[repr(C)]
#[derive(Default)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn GetCurrentProcess() -> isize;
    fn SetThreadAffinityMask(h: isize, mask: usize) -> usize;
    fn SetThreadPriority(h: isize, priority: i32) -> i32;
    fn GetProcessTimes(h: isize, c: *mut u64, e: *mut u64, k: *mut u64, u: *mut u64) -> i32;
    fn K32GetProcessMemoryInfo(h: isize, p: *mut ProcessMemoryCounters, cb: u32) -> i32;
    fn SetProcessInformation(h: isize, class: i32, info: *const PowerThrottlingState, size: u32) -> i32;
}

/// PROCESS_POWER_THROTTLING_STATE (processthreadsapi.h)
#[repr(C)]
struct PowerThrottlingState {
    version: u32,
    control_mask: u32,
    state_mask: u32,
}
const PROCESS_POWER_THROTTLING: i32 = 4; // ProcessPowerThrottling
const THROTTLE_EXECUTION_SPEED: u32 = 0x1;
const THROTTLE_IGNORE_TIMER_RESOLUTION: u32 = 0x4;

/// Opt this process out of Windows 11 power throttling: always honour its timer-resolution
/// request and never run it under EcoQoS. Windows may otherwise ignore timeBeginPeriod(1)
/// for a process without a visible window, so Sleep falls back to 15.6 ms granularity.
/// Added in the full recheck (2026-12-03); recorded in run.json as "timer_fix".
fn opt_out_power_throttling() -> bool {
    let st = PowerThrottlingState {
        version: 1,
        control_mask: THROTTLE_EXECUTION_SPEED | THROTTLE_IGNORE_TIMER_RESOLUTION,
        state_mask: 0,
    };
    unsafe {
        SetProcessInformation(GetCurrentProcess(), PROCESS_POWER_THROTTLING, &st, std::mem::size_of::<PowerThrottlingState>() as u32) != 0
    }
}
#[link(name = "winmm")]
extern "system" {
    fn timeBeginPeriod(u: u32) -> u32;
}
const PRIO_BELOW_NORMAL: i32 = -1;
const PRIO_TIME_CRITICAL: i32 = 15;

fn pin_current_thread(core: usize, priority: Option<i32>) -> bool {
    unsafe {
        let h = GetCurrentThread();
        let ok = SetThreadAffinityMask(h, 1usize << core) != 0;
        if let Some(p) = priority {
            SetThreadPriority(h, p);
        }
        ok
    }
}

fn process_cpu_s() -> f64 {
    let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
    (k + u) as f64 * 1e-7
}

fn peak_working_set_mb() -> f64 {
    let mut m = ProcessMemoryCounters { cb: std::mem::size_of::<ProcessMemoryCounters>() as u32, ..Default::default() };
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut m, m.cb) };
    m.peak_working_set_size as f64 / (1024.0 * 1024.0)
}

// ---------------------------------------------------------------- messages
#[derive(Clone, Copy, Default)]
struct DspMsg {
    i: u32,
    f0: f32,
    clarity: f32,
    exec_us: f32,
    t_avail: f64,
}

#[derive(Clone, Copy, Default)]
struct Req {
    seq: u64,
    j: u32,
    t_send: f64,
}

#[derive(Clone, Copy, Default)]
struct Res {
    seq: u64,
    j: u32,
    f0: f32,
    conf: f32,
    infer_ms: f32,
    t_start: f64,
    t_done: f64,
    ok: bool,
}

struct Shared {
    samples_written: AtomicU64,
    audio_late_blocks: AtomicU64,
    audio_overruns: AtomicU64,
    audio_max_us: AtomicU64,
    dsp_ring_full: AtomicU64,
    ai_ring_full: AtomicU64,
    stop: AtomicBool,
    worker_ready: AtomicBool,
    worker_error: AtomicBool,
}

// ---------------------------------------------------------------- MPM (thesis_recheck.mpm_frame)
struct Mpm {
    x: Vec<f64>,
    nsdf: Vec<f64>,
    cum: Vec<f64>,
}

impl Mpm {
    fn new() -> Self {
        Self { x: vec![0.0; DSP_WIN], nsdf: vec![0.0; DSP_WIN / 2 + 1], cum: vec![0.0; DSP_WIN + 1] }
    }

    fn parabolic(v: &[f64], idx: usize) -> f64 {
        if idx == 0 || idx >= v.len() - 1 {
            return idx as f64;
        }
        let d = v[idx - 1] - 2.0 * v[idx] + v[idx + 1];
        if d.abs() < 1e-12 {
            return idx as f64;
        }
        idx as f64 + 0.5 * (v[idx - 1] - v[idx + 1]) / d
    }

    /// Returns (f0, clarity); allocation-free.
    fn frame(&mut self) -> (f64, f64) {
        let n = DSP_WIN;
        let tau_min = 2usize.max((SR / FMAX) as usize);
        let tau_max = (n / 2).min((SR / FMIN) as usize);
        let x = &self.x;
        self.cum[0] = 0.0;
        for k in 0..n {
            self.cum[k + 1] = self.cum[k] + x[k] * x[k];
        }
        for tau in 0..=tau_max {
            let mut acf = 0.0;
            for t in 0..n - tau {
                acf += x[t] * x[t + tau];
            }
            let norm = self.cum[n - tau] + (self.cum[n] - self.cum[tau]);
            self.nsdf[tau] = 2.0 * acf / (norm + 1e-12);
        }
        let nsdf = &self.nsdf[..=tau_max];
        let mut search_start = tau_min;
        for k in (0..tau_min).rev() {
            if nsdf[k] < 0.0 {
                search_start = k;
                break;
            }
        }
        let sub = &nsdf[search_start..];
        if sub.len() < 3 {
            return (0.0, 0.0);
        }
        let mut max_peak = f64::NEG_INFINITY;
        for k in 1..sub.len() - 1 {
            if sub[k] > sub[k - 1] && sub[k] >= sub[k + 1] && sub[k] > 0.2 {
                max_peak = max_peak.max(sub[k]);
            }
        }
        if !max_peak.is_finite() {
            return (0.0, 0.0);
        }
        let threshold = 0.85 * max_peak;
        let mut chosen = usize::MAX;
        for k in 1..sub.len() - 1 {
            if sub[k] > sub[k - 1] && sub[k] >= sub[k + 1] && sub[k] > 0.2 && sub[k] >= threshold {
                chosen = k + search_start;
                break;
            }
        }
        if chosen < tau_min {
            return (0.0, 0.0);
        }
        let refined = Self::parabolic(nsdf, chosen);
        if refined > 0.0 {
            (SR / refined, nsdf[chosen])
        } else {
            (0.0, 0.0)
        }
    }
}

// ---------------------------------------------------------------- audio-callback emulator
fn audio_thread(
    clip: Arc<Vec<f32>>,
    t0: Instant,
    total_samples: u64,
    core: usize,
    mut dsp_tx: Producer<DspMsg>,
    mut ai_tx: Producer<f32>,
    sh: Arc<Shared>,
) {
    pin_current_thread(core, Some(PRIO_TIME_CRITICAL));
    let mut hist = vec![0.0f32; 4096]; // preallocated; indexed modulo 4096
    let mut mpm = Mpm::new();
    let mut next_dsp_end: u64 = DSP_WIN as u64;
    let mut written: u64 = 0;
    let block_s = HOP as f64 / SR;
    let n_clip = clip.len() as u64;
    let mut b: u64 = 0;
    while written + HOP as u64 <= total_samples && !sh.stop.load(Ordering::Relaxed) {
        let due = t0 + Duration::from_secs_f64((b + 1) as f64 * block_s);
        let now = Instant::now();
        if due > now {
            let wait = due - now;
            if wait > Duration::from_micros(1500) {
                thread::sleep(wait - Duration::from_micros(1500));
            }
            while Instant::now() < due {
                std::hint::spin_loop();
            }
        } else if now - due > Duration::from_secs_f64(block_s) {
            sh.audio_late_blocks.fetch_add(1, Ordering::Relaxed);
        }
        let start = Instant::now();
        for k in 0..HOP as u64 {
            let s = clip[((written + k) % n_clip) as usize];
            hist[((written + k) % 4096) as usize] = s;
            if ai_tx.push(s).is_err() {
                sh.ai_ring_full.fetch_add(1, Ordering::Relaxed);
            }
        }
        written += HOP as u64;
        while next_dsp_end <= written {
            let t_dsp = Instant::now();
            let s0 = next_dsp_end - DSP_WIN as u64;
            for k in 0..DSP_WIN {
                mpm.x[k] = hist[((s0 + k as u64) % 4096) as usize] as f64;
            }
            let (f0, clarity) = mpm.frame();
            let exec_us = t_dsp.elapsed().as_secs_f64() * 1e6;
            let msg = DspMsg {
                i: ((next_dsp_end - DSP_WIN as u64) / HOP as u64) as u32,
                f0: f0 as f32,
                clarity: clarity as f32,
                exec_us: exec_us as f32,
                t_avail: (Instant::now() - t0).as_secs_f64(),
            };
            if dsp_tx.push(msg).is_err() {
                sh.dsp_ring_full.fetch_add(1, Ordering::Relaxed);
            }
            next_dsp_end += HOP as u64;
        }
        sh.samples_written.store(written, Ordering::Release);
        let us = start.elapsed().as_micros() as u64;
        sh.audio_max_us.fetch_max(us, Ordering::Relaxed);
        if us as f64 > block_s * 1e6 {
            sh.audio_overruns.fetch_add(1, Ordering::Relaxed);
        }
        b += 1;
    }
}

// ---------------------------------------------------------------- SwiftF0 worker
struct Resampler {
    h: Vec<f64>,
    up: usize,
    down: usize,
    n_pre_remove: usize,
}

impl Resampler {
    /// y[m] = sum_i x[i] h[(m + n_pre_remove) * down - i * up]  (== scipy resample_poly, zero padding)
    fn run(&self, x: &[f64], y: &mut Vec<f32>) {
        let n_out = (x.len() * self.up).div_ceil(self.down);
        y.clear();
        for m in 0..n_out {
            let j = (m + self.n_pre_remove) * self.down;
            let i_lo = if j + 1 > self.h.len() { (j + 1 - self.h.len()).div_ceil(self.up) } else { 0 };
            let i_hi = (j / self.up).min(x.len() - 1);
            let mut acc = 0.0;
            let mut i = i_lo;
            while i <= i_hi {
                acc += x[i] * self.h[j - i * self.up];
                i += 1;
            }
            y.push(acc as f32);
        }
    }
}

fn worker_thread(
    model: PathBuf,
    rs: Resampler,
    core: usize,
    t0_cell: Arc<std::sync::OnceLock<Instant>>,
    mut ai_rx: Consumer<f32>,
    mut req_rx: Consumer<Req>,
    mut res_tx: Producer<Res>,
    sh: Arc<Shared>,
) {
    pin_current_thread(core, Some(PRIO_BELOW_NORMAL));
    let mut session = match (|| -> ort::Result<Session> {
        let env = ort::init().with_name("phase7").build()?;
        let s = Session::builder(&env)?
            .with_intra_threads(1)?
            .with_inter_threads(1)?
            .with_intra_op_spinning(false)?
            .commit_from_file(&model)?;
        Ok(s)
    })() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[phase7] ort init failed: {e:?}");
            sh.worker_error.store(true, Ordering::Release);
            return;
        }
    };
    let mut hist = vec![0.0f32; AI_HIST];
    let mut wpos: u64 = 0;
    let mut win = vec![0.0f64; AI_WIN];
    let mut y: Vec<f32> = Vec::with_capacity(4096);
    let infer = |session: &mut Session, y: &Vec<f32>| -> ort::Result<(f32, f32)> {
        let n = y.len();
        let audio = Tensor::from_array(([1usize, n], y.clone()))?;
        let fmin = Tensor::from_array(((), vec![FMIN as f32]))?;
        let fmax = Tensor::from_array(((), vec![FMAX as f32]))?;
        let out = session.run(ort::inputs!["audio" => audio, "fmin" => fmin, "fmax" => fmax])?;
        let (_, pitch) = out["pitch"].try_extract_tensor::<f64>()?;
        let (_, conf) = out["confidence"].try_extract_tensor::<f32>()?;
        let n_frames = (n / 256).min(conf.len());
        if n_frames <= AI_FRAME_INDEX {
            return Ok((0.0, 0.0));
        }
        let idx = n_frames - 4; // [-4]
        let mut c = conf[idx] as f32;
        let peak = y[idx * 256..((idx + 1) * 256).min(n)].iter().fold(0.0f32, |a, v| a.max(v.abs()));
        if peak < SILENCE_PEAK {
            c = 0.0;
        }
        Ok((pitch[idx] as f32, c))
    };
    // warm-up, excluded from timing
    y.clear();
    y.extend(std::iter::repeat(0.0f32).take((AI_WIN * rs.up).div_ceil(rs.down)));
    for _ in 0..5 {
        if let Err(e) = infer(&mut session, &y) {
            eprintln!("[phase7] warm-up inference failed: {e:?}");
            sh.worker_error.store(true, Ordering::Release);
            return;
        }
    }
    sh.worker_ready.store(true, Ordering::Release);
    let t0 = loop {
        if let Some(t) = t0_cell.get() {
            break *t;
        }
        if sh.stop.load(Ordering::Relaxed) {
            return;
        }
        thread::sleep(Duration::from_millis(1));
    };
    loop {
        while let Ok(s) = ai_rx.pop() {
            hist[(wpos % AI_HIST as u64) as usize] = s;
            wpos += 1;
        }
        let r = match req_rx.pop() {
            Ok(r) => r,
            Err(_) => {
                if sh.stop.load(Ordering::Relaxed) {
                    return;
                }
                thread::park_timeout(Duration::from_millis(1));
                continue;
            }
        };
        let end = AI_WIN as u64 + r.j as u64 * HOP as u64;
        while wpos < end {
            while let Ok(s) = ai_rx.pop() {
                hist[(wpos % AI_HIST as u64) as usize] = s;
                wpos += 1;
            }
            if wpos < end {
                std::hint::spin_loop();
            }
        }
        let t_start = (Instant::now() - t0).as_secs_f64();
        let ts = Instant::now();
        let mut res = Res { seq: r.seq, j: r.j, t_start, ..Default::default() };
        if wpos - end + AI_WIN as u64 <= AI_HIST as u64 {
            let s0 = end - AI_WIN as u64;
            for k in 0..AI_WIN {
                win[k] = hist[((s0 + k as u64) % AI_HIST as u64) as usize] as f64;
            }
            rs.run(&win, &mut y);
            match infer(&mut session, &y) {
                Ok((f0, c)) => {
                    res.f0 = f0;
                    res.conf = c;
                    res.ok = true;
                }
                Err(e) => eprintln!("[phase7] inference failed: {e:?}"),
            }
        }
        res.infer_ms = (ts.elapsed().as_secs_f64() * 1000.0) as f32;
        res.t_done = (Instant::now() - t0).as_secs_f64();
        while res_tx.push(res).is_err() {
            thread::sleep(Duration::from_micros(200));
            if sh.stop.load(Ordering::Relaxed) {
                return;
            }
        }
    }
}

// ---------------------------------------------------------------- configuration
#[derive(Clone)]
struct Config {
    mode: String, // ramp | const | ref
    load: f64,
    governor: bool,
    duration_s: f64,
    out: PathBuf,
    main_core: usize,
    audio_core: usize,
    run_id: String,
    timer_fix: bool,
}

impl Config {
    fn from_args() -> Self {
        let args: Vec<String> = Os::singleton().get_cmdline_user_args().as_slice().iter().map(|s| s.to_string()).collect();
        let get = |k: &str, d: &str| -> String {
            args.iter().position(|a| a == k).and_then(|i| args.get(i + 1).cloned()).unwrap_or_else(|| d.to_string())
        };
        let mode = get("--mode", "ref");
        let default_dur = if mode == "const" { "20" } else { "65" };
        Self {
            load: get("--load", "0").parse().unwrap_or(0.0),
            governor: get("--gov", "off") == "on",
            duration_s: get("--dur", default_dur).parse().unwrap_or(65.0),
            out: PathBuf::from(get("--out", "phase7_out")),
            main_core: get("--main-core", "4").parse().unwrap_or(4),
            audio_core: get("--audio-core", "8").parse().unwrap_or(8),
            run_id: get("--run-id", "run"),
            timer_fix: get("--timer-fix", "off") == "on",
            mode,
        }
    }

    fn load_at(&self, t: f64) -> f64 {
        if t < 5.0 {
            return 0.0;
        }
        match self.mode.as_str() {
            "ramp" => ((t - 5.0) / 60.0).clamp(0.0, 1.0),
            "const" => self.load,
            _ => 0.0,
        }
    }
}

// ---------------------------------------------------------------- per-hop logs
#[derive(Clone, Copy, Default)]
struct AiHop {
    state: u8, // 0 none, 1 skipped, 2 sent, 3 returned
    seq: u64,
    t_send: f64,
    t_start: f64,
    t_done: f64,
    t_drain: f64,
    f0: f32,
    conf: f32,
    infer_ms: f32,
    applied: bool,
    stale: bool,
}

#[derive(Clone, Copy, Default)]
struct FrameRow {
    t: f64,
    delta_ms: f64,
    load: f64,
    busy_ms: f64,
    work_ms: f64,
    dsp_rx: u32,
    dsp_max_us: f32,
    opps: u32,
    sent: u32,
    skipped: u32,
    outstanding: u32,
    res_rx: u32,
    applied: u32,
    stale: u32,
    infer_mean_ms: f64,
    c_est_ms: f64,
    audio_overruns: u64,
    audio_late: u64,
}

// ---------------------------------------------------------------- Godot node
#[derive(GodotClass)]
#[class(base=Node)]
pub struct HybridPitchEngine {
    base: Base<Node>,
    cfg: Option<Config>,
    t0: Option<Instant>,
    sh: Option<Arc<Shared>>,
    dsp_rx: Option<Consumer<DspMsg>>,
    req_tx: Option<Producer<Req>>,
    res_rx: Option<Consumer<Res>>,
    worker: Option<JoinHandle<()>>,
    audio: Option<JoinHandle<()>>,
    dsp_log: Vec<(f32, f32, f32, f64, f64)>,
    ai_log: Vec<AiHop>,
    frames: Vec<FrameRow>,
    next_j: u32,
    seq: u64,
    last_applied_seq: u64,
    outstanding: u32,
    c_hist: [f64; 32],
    c_n: usize,
    req_ring_full: u64,
    cpu0: f64,
    last_frame: Option<Instant>,
    done: bool,
}

#[godot_api]
impl INode for HybridPitchEngine {
    fn init(base: Base<Node>) -> Self {
        Self {
            base,
            cfg: None,
            t0: None,
            sh: None,
            dsp_rx: None,
            req_tx: None,
            res_rx: None,
            worker: None,
            audio: None,
            dsp_log: Vec::new(),
            ai_log: Vec::new(),
            frames: Vec::new(),
            next_j: 0,
            seq: 0,
            last_applied_seq: 0,
            outstanding: 0,
            c_hist: [C_INIT_MS; 32],
            c_n: 0,
            req_ring_full: 0,
            cpu0: 0.0,
            last_frame: None,
            done: false,
        }
    }

    fn ready(&mut self) {
        let cfg = Config::from_args();
        let timer_fix_ok = if cfg.timer_fix { opt_out_power_throttling() } else { false };
        unsafe { timeBeginPeriod(1) };
        Engine::singleton().set_max_fps(30);
        let ps = ProjectSettings::singleton();
        let data = PathBuf::from(ps.globalize_path("res://phase7_data").to_string());
        let model = PathBuf::from(ps.globalize_path("res://models/swiftf0.onnx").to_string());
        let clip: Vec<f32> = std::fs::read(data.join("clip_f32.raw"))
            .expect("clip_f32.raw")
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let h: Vec<f64> = std::fs::read(data.join("resample_h.f64"))
            .expect("resample_h.f64")
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let rs = Resampler { h, up: 160, down: 441, n_pre_remove: 11 };
        let clip = Arc::new(clip);

        let main_pinned = pin_current_thread(cfg.main_core, None);
        let sh = Arc::new(Shared {
            samples_written: AtomicU64::new(0),
            audio_late_blocks: AtomicU64::new(0),
            audio_overruns: AtomicU64::new(0),
            audio_max_us: AtomicU64::new(0),
            dsp_ring_full: AtomicU64::new(0),
            ai_ring_full: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            worker_ready: AtomicBool::new(false),
            worker_error: AtomicBool::new(false),
        });
        let (dsp_tx, dsp_rx) = RingBuffer::<DspMsg>::new(4096);
        let (ai_tx, ai_rx) = RingBuffer::<f32>::new(1 << 20);
        let (req_tx, req_rx) = RingBuffer::<Req>::new(1 << 14);
        let (res_tx, res_rx) = RingBuffer::<Res>::new(1 << 14);
        let t0_cell = Arc::new(std::sync::OnceLock::new());
        let w = {
            let (sh, t0c, core) = (sh.clone(), t0_cell.clone(), cfg.main_core);
            thread::Builder::new()
                .name("swiftf0-worker".into())
                .spawn(move || worker_thread(model, rs, core, t0c, ai_rx, req_rx, res_tx, sh))
                .unwrap()
        };
        while !sh.worker_ready.load(Ordering::Acquire) {
            if sh.worker_error.load(Ordering::Acquire) {
                godot_error!("[phase7] worker failed to start");
                self.base().get_tree().quit();
                return;
            }
            thread::sleep(Duration::from_millis(5));
        }
        let t0 = Instant::now() + Duration::from_millis(300);
        t0_cell.set(t0).ok();
        let total = (cfg.duration_s * SR) as u64 + 2 * SR as u64;
        let a = {
            let (sh, clip, core) = (sh.clone(), clip.clone(), cfg.audio_core);
            thread::Builder::new()
                .name("audio-emulator".into())
                .spawn(move || audio_thread(clip, t0, total, core, dsp_tx, ai_tx, sh))
                .unwrap()
        };
        let max_hops = (total as usize) / HOP + 16;
        self.dsp_log = vec![(f32::NAN, f32::NAN, f32::NAN, f64::NAN, f64::NAN); max_hops];
        self.ai_log = vec![AiHop::default(); max_hops];
        self.frames = Vec::with_capacity(((cfg.duration_s + 5.0) * 40.0) as usize);
        godot_print!(
            "[phase7] {} mode={} load={} gov={} dur={}s main_core={} (pinned={}) audio_core={} timer_fix={} (applied={})",
            cfg.run_id, cfg.mode, cfg.load, cfg.governor, cfg.duration_s, cfg.main_core, main_pinned, cfg.audio_core,
            cfg.timer_fix, timer_fix_ok
        );
        self.cpu0 = process_cpu_s();
        self.cfg = Some(cfg);
        self.t0 = Some(t0);
        self.sh = Some(sh);
        self.dsp_rx = Some(dsp_rx);
        self.req_tx = Some(req_tx);
        self.res_rx = Some(res_rx);
        self.worker = Some(w);
        self.audio = Some(a);
    }

    fn process(&mut self, _delta: f64) {
        if self.done || self.cfg.is_none() {
            return;
        }
        let fs = Instant::now();
        let t0 = self.t0.unwrap();
        let delta_ms = self.last_frame.map(|l| (fs - l).as_secs_f64() * 1000.0).unwrap_or(f64::NAN);
        self.last_frame = Some(fs);
        if fs < t0 {
            return;
        }
        let t = (fs - t0).as_secs_f64();
        let cfg = self.cfg.clone().unwrap();
        let load = cfg.load_at(t);
        // 1. synthetic main-thread load
        let busy_target = Duration::from_secs_f64(load * FRAME_MS / 1000.0);
        while fs.elapsed() < busy_target {
            std::hint::spin_loop();
        }
        let busy_ms = fs.elapsed().as_secs_f64() * 1000.0;
        let mut row = FrameRow { t, delta_ms, load, busy_ms, ..Default::default() };
        let now_s = |t0: Instant| (Instant::now() - t0).as_secs_f64();

        // 2. drain DSP results
        let dsp_rx = self.dsp_rx.as_mut().unwrap();
        while let Ok(m) = dsp_rx.pop() {
            if (m.i as usize) < self.dsp_log.len() {
                self.dsp_log[m.i as usize] = (m.f0, m.clarity, m.exec_us, m.t_avail, now_s(t0));
            }
            row.dsp_rx += 1;
            row.dsp_max_us = row.dsp_max_us.max(m.exec_us);
        }
        // 3. drain neural results: deadline + sequence-tag stale rejection, naive switching applies
        let res_rx = self.res_rx.as_mut().unwrap();
        let mut infer_sum = 0.0;
        while let Ok(r) = res_rx.pop() {
            self.outstanding = self.outstanding.saturating_sub(1);
            row.res_rx += 1;
            infer_sum += r.infer_ms as f64;
            self.c_hist[self.c_n % 32] = r.infer_ms as f64;
            self.c_n += 1;
            let t_drain = now_s(t0);
            let frame_time = r.j as f64 * HOP as f64 / SR + AI_FRAME_OFFSET_S;
            let fresh = r.ok && t_drain - frame_time <= DEADLINE_S && r.seq > self.last_applied_seq;
            if let Some(h) = self.ai_log.get_mut(r.j as usize) {
                h.state = 3;
                h.t_start = r.t_start;
                h.t_done = r.t_done;
                h.t_drain = t_drain;
                h.f0 = r.f0;
                h.conf = r.conf;
                h.infer_ms = r.infer_ms;
                h.applied = fresh;
                h.stale = !fresh;
            }
            if fresh {
                self.last_applied_seq = r.seq;
                row.applied += 1;
            } else {
                row.stale += 1;
            }
        }
        if row.res_rx > 0 {
            row.infer_mean_ms = infer_sum / row.res_rx as f64;
        }
        let n_c = self.c_n.min(32);
        let c_est = if n_c == 0 {
            C_INIT_MS
        } else {
            let mut v: [f64; 32] = self.c_hist;
            let s = &mut v[..n_c];
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if n_c % 2 == 1 { s[n_c / 2] } else { 0.5 * (s[n_c / 2 - 1] + s[n_c / 2]) }
        };
        row.c_est_ms = c_est;
        // 4. request opportunities since last frame
        let sh = self.sh.clone().unwrap();
        let written = sh.samples_written.load(Ordering::Acquire);
        let mut admitted: u32 = 0;
        let mut pushed = false;
        while (AI_WIN as u64 + self.next_j as u64 * HOP as u64) <= written {
            let j = self.next_j;
            self.next_j += 1;
            row.opps += 1;
            let admit = if cfg.governor {
                let busy_now = fs.elapsed().as_secs_f64() * 1000.0;
                busy_now + (admitted as f64 + 1.0) * c_est <= FRAME_MS && self.outstanding <= 1
            } else {
                true
            };
            let slot = self.ai_log.get_mut(j as usize);
            if !admit {
                row.skipped += 1;
                if let Some(h) = slot {
                    h.state = 1;
                }
                continue;
            }
            self.seq += 1;
            let req = Req { seq: self.seq, j, t_send: now_s(t0) };
            if self.req_tx.as_mut().unwrap().push(req).is_err() {
                self.req_ring_full += 1;
                row.skipped += 1;
                continue;
            }
            if let Some(h) = slot {
                h.state = 2;
                h.seq = req.seq;
                h.t_send = req.t_send;
            }
            admitted += 1;
            row.sent += 1;
            self.outstanding += 1;
            pushed = true;
        }
        if pushed {
            if let Some(w) = &self.worker {
                w.thread().unpark();
            }
        }
        row.outstanding = self.outstanding;
        row.audio_overruns = sh.audio_overruns.load(Ordering::Relaxed);
        row.audio_late = sh.audio_late_blocks.load(Ordering::Relaxed);
        row.work_ms = fs.elapsed().as_secs_f64() * 1000.0;
        self.frames.push(row);

        if t >= cfg.duration_s {
            self.finish();
        }
    }
}

impl HybridPitchEngine {
    fn finish(&mut self) {
        self.done = true;
        let cfg = self.cfg.clone().unwrap();
        let sh = self.sh.clone().unwrap();
        let cpu_s = process_cpu_s() - self.cpu0;
        sh.stop.store(true, Ordering::Release);
        if let Some(w) = &self.worker {
            w.thread().unpark();
        }
        if let Some(a) = self.audio.take() {
            let _ = a.join();
        }
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        let out = &cfg.out;
        std::fs::create_dir_all(out).ok();
        let mut s = String::from("t,delta_ms,load,busy_ms,work_ms,dsp_rx,dsp_max_us,opps,sent,skipped,outstanding,res_rx,applied,stale,infer_mean_ms,c_est_ms,audio_overruns,audio_late\n");
        for r in &self.frames {
            let _ = writeln!(
                s,
                "{:.6},{:.4},{:.4},{:.4},{:.4},{},{:.1},{},{},{},{},{},{},{},{:.4},{:.4},{},{}",
                r.t, r.delta_ms, r.load, r.busy_ms, r.work_ms, r.dsp_rx, r.dsp_max_us, r.opps, r.sent, r.skipped,
                r.outstanding, r.res_rx, r.applied, r.stale, r.infer_mean_ms, r.c_est_ms, r.audio_overruns, r.audio_late
            );
        }
        std::fs::write(out.join("frames.csv"), s).ok();
        let mut s = String::from("i,frame_time,f0,clarity,exec_us,t_avail,t_drain\n");
        for (i, d) in self.dsp_log.iter().enumerate() {
            if d.3.is_nan() {
                continue;
            }
            let ft = (i * HOP) as f64 / SR + DSP_WIN as f64 / 2.0 / SR;
            let _ = writeln!(s, "{},{:.9},{:.6},{:.6},{:.2},{:.6},{:.6}", i, ft, d.0, d.1, d.2, d.3, d.4);
        }
        std::fs::write(out.join("hops_dsp.csv"), s).ok();
        let mut s = String::from("j,frame_time,state,seq,t_send,t_start,t_done,t_drain,f0,conf,infer_ms,applied,stale\n");
        for (j, h) in self.ai_log.iter().enumerate() {
            if h.state == 0 {
                continue;
            }
            let ft = (j * HOP) as f64 / SR + AI_FRAME_OFFSET_S;
            let _ = writeln!(
                s,
                "{},{:.9},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{},{}",
                j, ft, h.state, h.seq, h.t_send, h.t_start, h.t_done, h.t_drain, h.f0, h.conf, h.infer_ms,
                h.applied as u8, h.stale as u8
            );
        }
        std::fs::write(out.join("hops_ai.csv"), s).ok();
        let run = format!(
            "{{\n  \"run_id\": \"{}\",\n  \"timer_fix\": {},\n  \"mode\": \"{}\",\n  \"load\": {},\n  \"governor\": {},\n  \"duration_s\": {},\n  \"main_core\": {},\n  \"audio_core\": {},\n  \"frame_budget_ms\": {},\n  \"deadline_ms\": {},\n  \"process_cpu_s\": {:.4},\n  \"peak_working_set_mb\": {:.2},\n  \"audio_overruns\": {},\n  \"audio_late_blocks\": {},\n  \"audio_max_block_us\": {},\n  \"dsp_ring_full\": {},\n  \"ai_ring_full\": {},\n  \"req_ring_full\": {},\n  \"requests_sent\": {},\n  \"godot\": \"{}\",\n  \"ort\": \"2.0.0-rc.15\",\n  \"os\": \"{}\"\n}}\n",
            cfg.run_id, cfg.timer_fix, cfg.mode, cfg.load, cfg.governor, cfg.duration_s, cfg.main_core, cfg.audio_core, FRAME_MS,
            DEADLINE_S * 1000.0, cpu_s, peak_working_set_mb(), sh.audio_overruns.load(Ordering::Relaxed),
            sh.audio_late_blocks.load(Ordering::Relaxed), sh.audio_max_us.load(Ordering::Relaxed),
            sh.dsp_ring_full.load(Ordering::Relaxed), sh.ai_ring_full.load(Ordering::Relaxed), self.req_ring_full,
            self.seq, Engine::singleton().get_version_info().get("string").map(|v| v.to_string()).unwrap_or_default(),
            Os::singleton().get_name()
        );
        std::fs::write(out.join("run.json"), run).ok();
        godot_print!("[phase7] {} done: {} frames, {} requests", cfg.run_id, self.frames.len(), self.seq);
        self.base().get_tree().quit();
    }
}
