//! Render worker pool for active voices, convolutions, and sympathetic-bank stages.
//!
//! Each worker owns a `WorkerScratch` and writes a voice's bridge-force output into that
//! voice's `VoiceOut` slot. Workers take jobs from an atomic counter; the audio thread
//! participates as worker 0. Helpers spin briefly and then park between blocks, and are
//! pinned from `DUSSEK_RENDER_CPUS` when configured. After the barrier the engine reduces
//! the per-voice and per-worker buffers in a fixed order. Callers enable the pool with
//! `Engine::set_render_threads`; one thread selects the serial path.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

use crate::convolution::Convolver;
use crate::engine::BASE;
use crate::instrument::Note;
use crate::kernel::{self, LANES, Lane};
use crate::voice::Voice;

#[derive(Clone, Copy)]
pub(crate) struct VoiceJob {
    pub voice: usize,
    pub own_path: bool,
    pub apart: bool,
    pub phantom: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct JobConfig {
    pub n: usize,
    pub zoned: bool,
    pub motor: bool,
    pub mix_strings: bool,
    pub grooves: f64,
    pub buzz: f64,
    pub membrane: f64,
    pub ff_force: f64,
    pub tube_gain: [f64; BASE],
}

#[repr(align(64))]
pub(crate) struct VoiceOut {
    pub v: [f64; BASE],
    pub h: [f64; BASE],
}

impl Default for VoiceOut {
    fn default() -> Self {
        VoiceOut { v: [0.0; BASE], h: [0.0; BASE] }
    }
}

#[repr(align(64))]
pub(crate) struct WorkerScratch {
    pub acc_v: [Lane; BASE],
    pub acc_h: [Lane; BASE],
    pub acc_t: [Lane; BASE],
    pub own_acc_v: [Lane; BASE],
    pub own_acc_h: [Lane; BASE],
    pub own_acc_t: [Lane; BASE],
    pub own_t: [f64; BASE],
    pub own_buzz: [f64; BASE],
}

impl Default for WorkerScratch {
    fn default() -> Self {
        WorkerScratch {
            acc_v: [[0.0; LANES]; BASE],
            acc_h: [[0.0; LANES]; BASE],
            acc_t: [[0.0; LANES]; BASE],
            own_acc_v: [[0.0; LANES]; BASE],
            own_acc_h: [[0.0; LANES]; BASE],
            own_acc_t: [[0.0; LANES]; BASE],
            own_t: [0.0; BASE],
            own_buzz: [0.0; BASE],
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ConvJob {
    pub conv: *mut Convolver,
    pub input: *const f32,
    pub out: *mut Vec<Vec<f32>>,
    pub target_room: bool,
}

// SAFETY: a ConvJob is a scratch descriptor passed between the engine thread and the pool
// under the same barrier discipline as the voice batch; it is cleared after every batch.
unsafe impl Send for ConvJob {}
unsafe impl Sync for ConvJob {}

/// A generic preallocated task: `run(ctx, worker)` executes one job, where `worker` is the
/// calling thread's pool slot (0 = main thread, 1.. = helpers).
pub(crate) type TaskFn = unsafe fn(*mut u8, usize);

#[derive(Clone, Copy)]
pub(crate) struct Task {
    pub run: TaskFn,
    pub ctx: *mut u8,
}

// SAFETY: task descriptors are scratch built by the engine and consumed only during one
// `run_tasks` call; the pointed-to data is kept alive until the barrier.
unsafe impl Send for Task {}
unsafe impl Sync for Task {}

unsafe fn execute_conv_job(jobs: *const ConvJob, job_index: usize) {
    // SAFETY: each convolver, input buffer and output buffer belongs to a distinct job;
    // the caller keeps them valid until `run_convs` returns.
    unsafe {
        let job = *jobs.add(job_index);
        let input = std::slice::from_raw_parts(job.input, BASE);
        let conv = &mut *job.conv;
        let out = &mut *job.out;
        conv.process(input, out);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Batch {
    pub jobs: *const VoiceJob,
    pub n_jobs: usize,
    pub voices: *mut Voice,
    pub notes: *const Note,
    pub outs: *mut VoiceOut,
    pub scratches: *mut WorkerScratch,
    pub cfg: JobConfig,
}

unsafe fn execute_job(batch: &Batch, worker: usize, job_index: usize) {
    // SAFETY: the job list and every per-voice slot are fixed for the duration of the batch;
    // each job index is claimed once from the atomic counter, and worker slots are disjoint.
    unsafe {
        let job = *batch.jobs.add(job_index);
        let voice = &mut *batch.voices.add(job.voice);
        let note = &*batch.notes.add(job.voice);
        let scratch = &mut *batch.scratches.add(worker);
        let out = &mut *batch.outs.add(job.voice);
        run_job(voice, note, scratch, out, &batch.cfg, &job);
    }
}

unsafe fn run_job(voice: &mut Voice, note: &Note, scratch: &mut WorkerScratch, out: &mut VoiceOut, cfg: &JobConfig, job: &VoiceJob) {
    let n = cfg.n;
    if job.own_path {
        let WorkerScratch { own_acc_v, own_acc_h, own_acc_t, own_t, own_buzz, .. } = scratch;
        let (av, ah, at) = (&mut own_acc_v[..n], &mut own_acc_h[..n], &mut own_acc_t[..n]);
        av.fill([0.0; LANES]);
        ah.fill([0.0; LANES]);
        at.fill([0.0; LANES]);
        own_t[..n].fill(0.0);
        own_buzz[..n].fill(0.0);
        let ov = &mut out.v[..n];
        let oh = &mut out.h[..n];
        ov.fill(0.0);
        oh.fill(0.0);
        voice.render(note, av, ah, at, ov, oh);
        kernel::lane_sums(av, ov);
        kernel::lane_sums(ah, oh);
        if note.tube.is_some() {
            kernel::lane_sums(at, own_t);
            for ((o, &t), &g) in ov.iter_mut().zip(own_t[..n].iter()).zip(cfg.tube_gain[..n].iter()) {
                *o += if cfg.motor { g * t } else { t };
            }
        }
        voice.grooves(cfg.grooves, ov);
        if voice.buzzing() {
            voice.buzz(cfg.buzz, ov, &mut own_buzz[..n]);
        }
        if job.phantom > 0.0 {
            voice.phantom(job.phantom, cfg.ff_force, ov, &mut own_buzz[..n]);
        }
        if cfg.membrane > 0.0 {
            voice.membrane(cfg.membrane * note.membrane_gain, ov, &mut own_buzz[..n]);
        }
        for (o, &b) in ov.iter_mut().zip(&own_buzz[..n]) {
            *o += b;
        }
    } else {
        let WorkerScratch { acc_v, acc_h, acc_t, .. } = scratch;
        let (av, ah, at) = (&mut acc_v[..n], &mut acc_h[..n], &mut acc_t[..n]);
        let ov = &mut out.v[..n];
        let oh = &mut out.h[..n];
        ov.fill(0.0);
        oh.fill(0.0);
        voice.render(note, av, ah, at, ov, oh);
        voice.grooves(cfg.grooves, ov);
    }
}

unsafe fn execute_work(work: Work, worker: usize, job_index: usize) {
    match work {
        Work::Voices(batch) => unsafe { execute_job(&batch, worker, job_index) },
        Work::Convs(jobs, _) => unsafe { execute_conv_job(jobs, job_index) },
        Work::Tasks(tasks, _) => unsafe {
            let task = &*tasks.add(job_index);
            (task.run)(task.ctx, worker);
        },
    }
}

/// Pin the calling thread to `cpu` using the cross-platform `core_affinity` crate.
/// A worker may widen its affinity beyond the mask inherited from the jalv process.
fn pin_current_thread(cpu: usize) {
    let _ = core_affinity::set_for_current(core_affinity::CoreId { id: cpu });
}

/// Raise the calling render worker's priority: SCHED_FIFO priority 80 on Unix, which sits
/// just below the PipeWire/JACK audio loop (FIFO 83) and the process LimitRTPRIO is 95.
/// Other platforms use the thread-priority crate's mapped priority.
fn set_realtime_priority(priority: i32) {
    let Ok(level) = u8::try_from(priority) else { return };
    let Ok(priority) = thread_priority::ThreadPriority::try_from(level) else { return };
    #[cfg(unix)]
    {
        use thread_priority::{RealtimeThreadSchedulePolicy, ThreadSchedulePolicy};
        let policy = ThreadSchedulePolicy::Realtime(RealtimeThreadSchedulePolicy::Fifo);
        let _ = thread_priority::set_thread_priority_and_policy(thread_priority::thread_native_id(), priority, policy);
    }
    #[cfg(not(unix))]
    {
        let _ = thread_priority::set_current_thread_priority(priority);
    }
}

fn render_cpus() -> Vec<usize> {
    std::env::var("DUSSEK_RENDER_CPUS")
        .ok()
        .map(|list| list.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        .unwrap_or_default()
}

#[derive(Clone, Copy)]
enum Work {
    Voices(Batch),
    Convs(*const ConvJob, usize),
    Tasks(*const Task, usize),
}

struct Shared {
    generation: AtomicU64,
    stop: AtomicBool,
    next: AtomicUsize,
    finished: AtomicUsize,
    batch: UnsafeCell<MaybeUninit<Work>>,
}

// SAFETY: the engine keeps all pointers in `batch` valid until every worker has finished its
// tasks and incremented `finished`; the generation Release/Acquire pair publishes the batch.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

pub(crate) struct RenderPool {
    shared: Arc<Shared>,
    helpers: usize,
    handles: Vec<JoinHandle<()>>,
    threads: Vec<Thread>,
}

impl RenderPool {
    pub(crate) fn new(total_threads: usize) -> Self {
        let helpers = total_threads.saturating_sub(1);
        let shared = Arc::new(Shared {
            generation: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            next: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            batch: UnsafeCell::new(MaybeUninit::uninit()),
        });
        let cpus = render_cpus();
        let mut handles = Vec::with_capacity(helpers);
        let mut threads = Vec::with_capacity(helpers);
        for id in 0..helpers {
            let shared = Arc::clone(&shared);
            let cpu = if cpus.is_empty() { None } else { Some(cpus[id % cpus.len()]) };
            let handle = thread::Builder::new()
                .name(format!("dussek-render-{id}"))
                .spawn(move || worker_loop(id, cpu, shared))
                .expect("spawn render worker");
            threads.push(handle.thread().clone());
            handles.push(handle);
        }
        RenderPool { shared, helpers, handles, threads }
    }

    fn dispatch(&self, work: Work, n_jobs: usize) {
        if n_jobs == 0 {
            return;
        }
        if self.helpers == 0 {
            for i in 0..n_jobs {
                // SAFETY: a single worker executes the whole batch; pointers are the caller's.
                unsafe { execute_work(work, 0, i) };
            }
            return;
        }
        self.shared.next.store(0, Ordering::Relaxed);
        self.shared.finished.store(0, Ordering::Relaxed);
        // SAFETY: no worker reads the work until the generation bump below, and the caller
        // waits until every helper has finished before it is overwritten.
        unsafe {
            *self.shared.batch.get() = MaybeUninit::new(work);
        }
        self.shared.generation.fetch_add(1, Ordering::Release);
        for thread in &self.threads {
            thread.unpark();
        }
        loop {
            let i = self.shared.next.fetch_add(1, Ordering::Relaxed);
            if i >= n_jobs {
                break;
            }
            // SAFETY: as in `execute_work`.
            unsafe { execute_work(work, 0, i) };
        }
        let mut spins = 0u32;
        while self.shared.finished.load(Ordering::Acquire) < self.helpers {
            spin_wait(&mut spins);
        }
    }

    /// Run one voice batch; the calling thread participates with worker slot 0 and waits for
    /// all helper workers before returning.
    pub(crate) fn run(&self, batch: Batch) {
        self.dispatch(Work::Voices(batch), batch.n_jobs);
    }

    /// Run convolution jobs on the same worker pool.
    pub(crate) fn run_convs(&self, jobs: &[ConvJob]) {
        self.dispatch(Work::Convs(jobs.as_ptr(), jobs.len()), jobs.len());
    }

    /// Run generic preallocated tasks on the same worker pool.
    pub(crate) fn run_tasks(&self, tasks: &[Task]) {
        self.dispatch(Work::Tasks(tasks.as_ptr(), tasks.len()), tasks.len());
    }

    /// Total worker slots including the main thread.
    pub(crate) fn threads(&self) -> usize {
        self.helpers + 1
    }
}

impl Drop for RenderPool {
    fn drop(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        self.shared.stop.store(true, Ordering::Relaxed);
        self.shared.generation.fetch_add(1, Ordering::Release);
        for thread in &self.threads {
            thread.unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop(id: usize, cpu: Option<usize>, shared: Arc<Shared>) {
    if let Some(cpu) = cpu {
        pin_current_thread(cpu);
    }
    set_realtime_priority(80);
    let _ftz = crate::engine::FlushDenormals::new();
    let mut seen = 0u64;
    const SPIN_LIMIT: u32 = 20_000;
    const SPIN_WINDOW: Duration = Duration::from_millis(1);
    loop {
        let wait_start = Instant::now();
        let mut spins = 0u32;
        let generation = loop {
            if shared.stop.load(Ordering::Relaxed) {
                return;
            }
            let generation = shared.generation.load(Ordering::Acquire);
            if generation != seen {
                seen = generation;
                break generation;
            }
            if spins < SPIN_LIMIT {
                std::hint::spin_loop();
                spins += 1;
                continue;
            }
            if spins & 255 != 0 {
                std::hint::spin_loop();
                spins = spins.saturating_add(1);
                continue;
            }
            if wait_start.elapsed() < SPIN_WINDOW {
                std::hint::spin_loop();
                spins = spins.saturating_add(1);
                continue;
            }
            thread::park();
        };
        let _ = generation;
        if shared.stop.load(Ordering::Relaxed) {
            return;
        }
        // SAFETY: the generation arrival acquires the published work; the main thread does
        // not overwrite it until every helper has incremented `finished`.
        let work = unsafe { (*shared.batch.get()).assume_init() };
        let n_jobs = match work {
            Work::Voices(batch) => batch.n_jobs,
            Work::Convs(_, n) => n,
            Work::Tasks(_, n) => n,
        };
        loop {
            let i = shared.next.fetch_add(1, Ordering::Relaxed);
            if i >= n_jobs {
                break;
            }
            // SAFETY: work pointers are live; worker slot id + 1 is exclusive to this thread.
            unsafe { execute_work(work, id + 1, i) };
        }
        shared.finished.fetch_add(1, Ordering::Release);
    }
}

fn spin_wait(spins: &mut u32) {
    if *spins < 256 {
        std::hint::spin_loop();
        *spins += 1;
    } else {
        thread::yield_now();
    }
}

#[cfg(test)]
mod tests {
    use crate::mic::MicPosition;
    use crate::{Engine, Event, Params, Tuning};

    fn compare(dir: &str, tuning: Tuning, params: Params, notes: &[(f64, u8)]) {
        let Ok(inst) = crate::Instrument::load(dir) else { return };
        let sr = 36000.0;
        let mut serial = Engine::with_tuning(inst.clone(), sr, tuning).unwrap();
        let mut parallel = Engine::with_tuning(inst, sr, tuning).unwrap();
        parallel.set_render_threads(4);
        serial.set_params(params);
        parallel.set_params(params);
        for e in [&mut serial, &mut parallel] {
            for &(t, key) in notes {
                e.queue((t * sr) as u64, Event::NoteOn { key, speed: 3.0 });
                e.queue(((t + 0.3) * sr) as u64, Event::KeyUp { key });
            }
        }
        let n = (0.6 * sr) as usize;
        let (mut l0, mut r0) = (vec![0.0f32; n], vec![0.0f32; n]);
        let (mut l1, mut r1) = (vec![0.0f32; n], vec![0.0f32; n]);
        serial.process(&mut l0, &mut r0);
        parallel.process(&mut l1, &mut r1);
        let diff = l0.iter().chain(&r0).zip(l1.iter().chain(&r1)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 2e-3, "{dir}: parallel vs serial max difference {diff}");
    }

    #[test]
    fn parallel_runs_active_voices_like_serial() {
        let Ok(inst) = crate::Instrument::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../instruments/grand_a")) else { return };
        let sr = 36000.0;
        let mut serial = Engine::with_tuning(inst.clone(), sr, Tuning::default()).unwrap();
        let mut parallel = Engine::with_tuning(inst, sr, Tuning::default()).unwrap();
        parallel.set_render_threads(4);
        let p = Params { detail: 0.25, room: -40.0, ..Params::default() };
        serial.set_params(p);
        parallel.set_params(p);
        for e in [&mut serial, &mut parallel] {
            e.queue(0, Event::NoteOn { key: 48, speed: 3.0 });
            e.queue((0.05 * sr) as u64, Event::NoteOn { key: 52, speed: 3.0 });
            e.queue((0.1 * sr) as u64, Event::NoteOn { key: 55, speed: 3.0 });
            e.queue((0.15 * sr) as u64, Event::KeyUp { key: 48 });
        }
        let n = (0.5 * sr) as usize;
        let (mut l0, mut r0) = (vec![0.0f32; n], vec![0.0f32; n]);
        let (mut l1, mut r1) = (vec![0.0f32; n], vec![0.0f32; n]);
        serial.process(&mut l0, &mut r0);
        parallel.process(&mut l1, &mut r1);
        let diff = l0.iter().chain(&r0).zip(l1.iter().chain(&r1)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 1e-3, "parallel vs serial max difference {diff}");
    }

    #[test]
    fn parallel_bank_and_end_block_match_serial() {
        let grand = concat!(env!("CARGO_MANIFEST_DIR"), "/../instruments/grand_a");
        let Ok(inst) = crate::Instrument::load(grand) else { return };
        let sr = 36000.0;
        let tuning = Tuning::default();
        let mut serial = Engine::with_tuning(inst.clone(), sr, tuning).unwrap();
        let mut parallel = Engine::with_tuning(inst, sr, tuning).unwrap();
        parallel.set_render_threads(4);
        let p = Params { detail: 0.25, room: -40.0, ..Params::default() };
        serial.set_params(p);
        parallel.set_params(p);
        for e in [&mut serial, &mut parallel] {
            e.queue(0, Event::PedalDown);
            for (t, key) in [(0.0, 36u8), (0.02, 40), (0.04, 43), (0.06, 48), (0.5, 52), (0.52, 55)] {
                e.queue((t * sr) as u64, Event::NoteOn { key, speed: 3.0 });
                e.queue(((t + 0.8) * sr) as u64, Event::KeyUp { key });
            }
            e.queue((1.4 * sr) as u64, Event::PedalUp);
            e.queue((1.7 * sr) as u64, Event::NoteOn { key: 60, speed: 2.0 });
        }
        let n = (2.0 * sr) as usize;
        let (mut l0, mut r0) = (vec![0.0f32; n], vec![0.0f32; n]);
        let (mut l1, mut r1) = (vec![0.0f32; n], vec![0.0f32; n]);
        serial.process(&mut l0, &mut r0);
        parallel.process(&mut l1, &mut r1);
        let diff = l0.iter().chain(&r0).zip(l1.iter().chain(&r1)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 5e-3, "parallel vs serial max difference {diff}");
    }

    #[test]
    fn parallel_large_pedal_bank_and_end_block_match_serial() {
        let grand = concat!(env!("CARGO_MANIFEST_DIR"), "/../instruments/grand_a");
        let Ok(inst) = crate::Instrument::load(grand) else { return };
        let sr = 36000.0;
        let tuning = Tuning::default();
        let mut serial = Engine::with_tuning(inst.clone(), sr, tuning).unwrap();
        let mut parallel = Engine::with_tuning(inst, sr, tuning).unwrap();
        parallel.set_render_threads(4);
        let p = Params { detail: 0.25, room: -40.0, ..Params::default() };
        serial.set_params(p);
        parallel.set_params(p);
        for e in [&mut serial, &mut parallel] {
            e.queue(0, Event::PedalDown);
            for (i, key) in (36u8..66).enumerate() {
                let t = i as f64 * 0.005;
                e.queue((t * sr) as u64, Event::NoteOn { key, speed: 3.0 });
                e.queue(((t + 0.6) * sr) as u64, Event::KeyUp { key });
            }
            e.queue((0.9 * sr) as u64, Event::PedalUp);
        }
        let n = (1.5 * sr) as usize;
        let (mut l0, mut r0) = (vec![0.0f32; n], vec![0.0f32; n]);
        let (mut l1, mut r1) = (vec![0.0f32; n], vec![0.0f32; n]);
        serial.process(&mut l0, &mut r0);
        parallel.process(&mut l1, &mut r1);
        let diff = l0.iter().chain(&r0).zip(l1.iter().chain(&r1)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 1e-2, "parallel vs serial max difference {diff}");
    }

    #[test]
    fn parallel_matches_serial_zoned_and_tube() {
        let grand = concat!(env!("CARGO_MANIFEST_DIR"), "/../instruments/grand_a");
        let tuning = Tuning { mic: MicPosition::from_index(2), ..Tuning::default() };
        compare(grand, tuning, Params { detail: 0.25, ..Params::default() }, &[(0.0, 48), (0.05, 52), (0.1, 55)]);
        let vib = concat!(env!("CARGO_MANIFEST_DIR"), "/../instruments/vibraphone");
        compare(vib, Tuning::default(), Params { detail: 0.5, motor: true, ..Params::default() }, &[(0.0, 72), (0.05, 76), (0.1, 79)]);
    }
}
