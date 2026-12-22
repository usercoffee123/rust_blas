use super::*;
use crate::ffi;
#[cfg(feature = "metal")]
use blas_rust::MetalGemmBackend;

pub(super) fn run(
    runner: &mut Runner,
    case: &Case,
    mut data: Data,
    rows: usize,
    width: usize,
    reuse: usize,
) {
    let weight_scale = (width as f64).sqrt().recip();
    let weights: Vec<_> = (0..width * width)
        .map(|_| (data.next() * weight_scale) as f32)
        .collect();
    let inputs: Vec<_> = (0..reuse * rows * width)
        .map(|_| data.next() as f32)
        .collect();
    let b = mat(&weights, width, width);
    let plane = rows * width;
    let mut controls = Vec::with_capacity(reuse * 12);
    for (invocation, a) in inputs.chunks_exact(plane).enumerate() {
        for sample in 0..12 {
            let i = (sample * 7 + invocation) % rows;
            let j = if sample == 0 {
                width - 1
            } else {
                (sample * 337 + invocation * 293) % width
            };
            let expected: f64 = (0..width)
                .map(|k| f64::from(a[i * width + k]) * f64::from(weights[k * width + j]))
                .sum();
            controls.push((invocation * plane + i * width + j, expected));
        }
    }
    measure(
        runner,
        case,
        2. * rows as f64 * width as f64 * width as f64 * reuse as f64,
        "GFLOP/s",
        |ctx, mode| {
            let mut output = vec![0.; reuse * plane];
            #[cfg(feature = "metal")]
            let prepared = if mode == Backend::Metal && reuse > 1 {
                ctx.metal
                    .prepare_rhs_for(
                        mat(&inputs[..plane], rows, width),
                        b,
                        &mut output[..plane],
                        Default::default(),
                    )
                    .map_err(|e| e.to_string())?
            } else {
                None
            };
            let mut observed_route = None;
            for (a, c) in inputs
                .chunks_exact(plane)
                .zip(output.chunks_exact_mut(plane))
            {
                let route = match mode {
                    Backend::OpenBlas => {
                        unsafe {
                            ffi::cblas_sgemm(
                                ffi::ROW_MAJOR,
                                ffi::NO_TRANS,
                                ffi::NO_TRANS,
                                rows as i32,
                                width as i32,
                                width as i32,
                                1.,
                                a.as_ptr(),
                                width as i32,
                                weights.as_ptr(),
                                width as i32,
                                0.,
                                c.as_mut_ptr(),
                                width as i32,
                            );
                        }
                        Route::OpenBlas
                    }
                    Backend::Portable | Backend::Native => {
                        let workspace = if mode == Backend::Portable {
                            &mut ctx.portable
                        } else {
                            &mut ctx.native
                        };
                        Route::cpu(
                            workspace
                                .mul_mat_into(mat(a, rows, width), b, c)
                                .map_err(|e| e.to_string())?,
                        )
                    }
                    #[cfg(feature = "metal")]
                    Backend::Metal => {
                        let a = mat(a, rows, width);
                        let backend = if let Some(prepared) = &prepared {
                            ctx.metal.mul_mat_into_prepared_rhs(a, prepared, c)
                        } else {
                            ctx.metal.mul_mat_into(a, b, c)
                        }
                        .map_err(|e| e.to_string())?;
                        match backend {
                            MetalGemmBackend::Metal => Route::Gpu,
                            MetalGemmBackend::Cpu(cpu) => Route::cpu(cpu),
                        }
                    }
                    #[cfg(not(feature = "metal"))]
                    Backend::Metal => unreachable!("Metal backend was not compiled in"),
                };
                observed_route = Some(match observed_route {
                    Some(first) if first != route => Route::Mixed,
                    _ => route,
                });
            }
            Ok((
                output,
                observed_route.expect("inference has at least one invocation"),
            ))
        },
        |output| {
            if output.iter().any(|result| !result.is_finite()) {
                return Err("inference produced a nonfinite result".into());
            }
            for &(index, expected) in &controls {
                let got = f64::from(output[index]);
                if (got - expected).abs() > 5e-5 * (1. + expected.abs()) {
                    return Err(format!(
                        "inference entry {index} is {got:e}, expected {expected:e}"
                    ));
                }
            }
            Ok(())
        },
    );
}
