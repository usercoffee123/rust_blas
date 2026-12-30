//! Scoped CPU dispatch controls for the comparison benchmark.

use crate::GemmBackend;
use std::cell::Cell;

#[derive(Clone, Copy, Default)]
struct State {
    portable: bool,
    native_used: bool,
}

thread_local! {
    static STATE: Cell<State> = Cell::new(State { portable: false, native_used: false });
}

struct Restore(State);

impl Drop for Restore {
    fn drop(&mut self) {
        STATE.set(self.0);
    }
}

pub use with_cpu_backend as with_qr_backend;

/// Run a scoped comparison and report native CPU kernel use.
pub fn with_cpu_backend<T>(portable: bool, run: impl FnOnce() -> T) -> (T, bool) {
    let _restore = Restore(STATE.replace(State {
        portable,
        ..State::default()
    }));
    let result = run();
    (result, STATE.get().native_used)
}

pub(crate) fn force_portable() -> bool {
    STATE.get().portable
}

pub(crate) fn record(backend: GemmBackend) {
    if matches!(
        backend,
        GemmBackend::Sme | GemmBackend::Custom("avx2" | "avx512")
    ) {
        let mut state = STATE.get();
        state.native_used = true;
        STATE.set(state);
    }
}
