//! Isolated Rust provider worker. The Python driver schedules one provider per process.

mod faer_worker;

fn main() -> std::process::ExitCode {
    faer_worker::main()
}
