//! Scoped LAPACK dispatch controls for the comparison benchmark.

use crate::GemmBackend;
use std::cell::Cell;

#[derive(Clone, Copy, Default)]
struct State {
    portable: bool,
    sme_used: bool,
}

thread_local! {
    static STATE: Cell<State> = Cell::new(State { portable: false, sme_used: false });
}

struct Restore(State);

impl Drop for Restore {
    fn drop(&mut self) {
        STATE.set(self.0);
    }
}

/// Runs a public LAPACK call with optional portable kernels and reports SME use.
pub fn with_qr_backend<T>(portable: bool, run: impl FnOnce() -> T) -> (T, bool) {
    let _restore = Restore(STATE.replace(State {
        portable,
        ..State::default()
    }));
    let result = run();
    (result, STATE.get().sme_used)
}

pub(super) fn force_portable() -> bool {
    STATE.get().portable
}

pub(super) fn record(backend: GemmBackend) {
    if backend == GemmBackend::Sme {
        let mut state = STATE.get();
        state.sme_used = true;
        STATE.set(state);
    }
}
