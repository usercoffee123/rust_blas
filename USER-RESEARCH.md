# Who would use Rust BLAS?

The [primary goal](ROADMAP.md) is OpenBLAS-level CPU performance in pure Rust.
These pilots test how much of that performance reaches applications, including
the cost of adapting existing buffers. Report both the Rust-to-OpenBLAS
comparison and the adapter overhead relative to the same Rust slice operation.

## Start with one migration

Target Rust developers who already store data in `ndarray`, solve many systems
with the same coefficients, and need to ship on Windows, Linux and macOS.
The first question to answer is whether they can remove a native BLAS setup
step, keep their existing buffers and understand when the library copies data.

Eight research assignments examined public reports, existing APIs and the
repository. They establish examples of friction and technical feasibility.
They do not measure market size. No downstream team has endorsed this plan.

## What the evidence changes

| Research area | Evidence | Decision |
| --- | --- | --- |
| Installation | [RuView issue 415](https://github.com/ruvnet/RuView/issues/415) traces a Windows build failure to an optional eigenvalue path pulling OpenBLAS into unrelated packages. [ndarray-linalg](https://github.com/rust-ndarray/ndarray-linalg#backend-features) explains backend selection. | Test a clean Windows consumer alongside Linux and macOS. Check the whole dependency graph. Removing one direct dependency may leave another that enables BLAS. |
| Array layouts | [ndarray's release history](https://github.com/rust-ndarray/ndarray/blob/master/RELEASES.md) records stride-related BLAS fixes. Our [adapter](src/ndarray_adapter.rs) already rejects many layouts that need packing. | Explain the cost of a view before users opt into copying. Test stepped, reversed, transposed and broadcast inputs and preserve unrelated output elements. |
| Existing alternatives | [faer](https://docs.rs/faer/latest/faer/) has extensive decompositions, [faer-ext](https://docs.rs/faer-ext/latest/faer_ext/) supports external views and [nalgebra](https://nalgebra.rs/docs/user_guide/decompositions_and_lapack/) supports reusable factors. | Compare complete tasks with existing libraries. Keep users' current array types. |
| Counterevidence | [linfa-linalg](https://docs.rs/linfa-linalg/0.2.1/linfa_linalg/) already provides pure Rust array algorithms. [ndarray-linalg's LU example](https://docs.rs/ndarray-linalg/latest/ndarray_linalg/solve/index.html) already reuses factors with vector inputs. | Test whether the combination of portable builds, repeated solves and clear copy rules gives someone a reason to switch. |
| Scientific computing | [Linfa's regression implementation](https://docs.rs/linfa-linear/0.8.1/src/linfa_linear/ols.rs.html) offers a realistic least-squares workload. [linfa-linear 0.8.1](https://docs.rs/linfa-linear/0.8.1/linfa_linear/) uses ndarray 0.16. This project uses 0.17. | Reproduce the workload in separate consumers using the same numeric data. Do not promise direct integration between incompatible array types. |
| Apple GPU | [Historical M4 measurements](current.md#prepared-rhs-and-the-revised-crossover) show substantial gains on some wide products with reused weights and little consistent gain for others. [Apple MPS](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication) already supplies matrix multiplication. | Test prepared weights and stacking already-available rows before adding another batching API. Include time waiting to form batches if inputs arrive individually. |
| NVIDIA GPU | [cudarc](https://docs.rs/cudarc/latest/cudarc/cublas/result/fn.gemm_ex.html) already exposes cuBLAS and requires callers to uphold pointer and layout invariants. [NVIDIA's transfer guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device) favors keeping intermediates on device. | Offer safe host views and explicit fallback first. Consider checked device-buffer interoperability if a measured chain spends most of its time moving data. |
| Safety and trust | [Cargo combines dependency features](https://doc.rust-lang.org/cargo/reference/features.html#feature-unification). The [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/documentation.html#function-docs-include-error-panic-and-safety-considerations-c-failure) call for documenting failures. | Verify runtime opt-in when another dependency enables GPU support. Document which errors preserve outputs and when in-place factorizations leave partial results. |

## Pilot 1 — migrate a repeated solve

Use the current `ndarray` feature and [downstream consumer](tests/ndarray-downstream).
The vector method borrows the right-hand side as a one-column matrix internally.

```rust
use blas_rust::ndarray_adapter::NdarrayWorkspace;
use ndarray::array;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = array![[2.0_f64, 1.0], [1.0, 3.0]];
    let mut work = NdarrayWorkspace::portable();
    let lu = work.lu_factor(a.view())?;
    for (mut b, expected) in [
        (array![4., 7.], array![1., 2.]),
        (array![5., 5.], array![2., 1.]),
    ] {
        work.solve_factored_vec_in_place(&lu, b.view_mut())?;
        assert!(b.iter().zip(&expected).all(|(x, y)| (x - y).abs() < 1e-12));
    }
    Ok(())
}
```

The owned LU factor copies the coefficients once. Inserting a singleton axis
changes view metadata. A contiguous right-hand side can be overwritten directly.
The adapter's copy policy does not promise zero internal allocations.

1. Run this migration and the existing multiple-column example on clean CI
   runners, including Windows MSVC. Record toolchain requirements and any
   extra setup. Inspect `cargo tree -e features` in the consumer.
2. Compare repeated one-shot solves with reused LU and Cholesky for 1, 8 and
   32 columns. Match precision and worker counts with faer and a native
   baseline. Report factor time, steady-state time, allocations and scaled
   residuals separately. Test singular inputs and padding integrity.
3. Instrument the adapter internally first. Report bytes packed per operand
   and bytes written back separately from output allocation and kernel scratch.
   If a user needs to decide before a call, expose a layout query that shares
   the execution planner. Test its predictions against observed copies.
4. Ask three independent developers with existing projects to try the migration
   once access is authorized. Record where they stall, what they would remove
   from their build and whether they keep the change. Ask what would make
   them stay with their existing solution. Do not infer demand from downloads.

**Proposed decision rule.** Continue investing in this migration if at least
two of three testers can complete it without maintainer help and at least one
would keep it for a concrete benefit. If only syntax is awkward, improve the
example first. If existing alternatives work equally well, investigate a
different task before growing the API. This small pilot guides priorities
and cannot estimate adoption rates.

## Pilot 2 — handle redundant regression inputs

Fit a full-rank design and then duplicate one column. Compare predictions,
residuals, rank at a documented cutoff, solution norm and elapsed time.
Different coefficient vectors may yield identical predictions. Use the existing
[regression fixtures](benches/blas_suite/workflows/linear.rs), QR and SVD
paths. Compare equivalent mathematical problems. Prototype an owned
`NdarrayWorkspace::least_squares` returning solution and rank only if preparing
the current `gelss` buffers causes user errors.

## Pilot 3 — reuse fixed weights on request

Use [the inference fixtures](benches/blas_suite/workflows/inference.rs) with
1, 8 and 32 uses. Compare the fastest enabled CPU path, ordinary GPU calls,
prepared weights and stacked rows. Record cold start, preparation, total
latency, peak memory, precision and the actual route on each device. Report
small cases where CPU wins. Add a dedicated device API only when the measured
bottleneck and a downstream use case justify maintaining it.

## Access before adoption

The [license notice](LICENSE) reserves rights and [Cargo.toml](Cargo.toml)
disables registry publication via [Cargo's publish setting](https://doc.rust-lang.org/cargo/reference/manifest.html#the-publish-field).
The owner can start with specifically authorized evaluators and a pinned
private checkout. Broader distribution needs an explicit owner decision on
permissions, packaging and support. Keep the current terms and release settings
until that decision is made.
