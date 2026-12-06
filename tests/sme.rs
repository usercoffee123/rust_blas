#![cfg(feature = "sme")]

use blas_rust::sme::{ShapeMismatch, Sme};

#[test]
fn checked_sme_multiply() {
    let Some(sme) = Sme::detect() else {
        assert!(
            !cfg!(all(target_arch = "aarch64", target_os = "macos"))
                || std::env::var_os("BLAS_REQUIRE_SME").is_none(),
            "SME support was required but is unavailable"
        );
        return;
    };
    let a = [1., 2., 3., 4., 5., 6.];
    let b = [7., 8., 9., 10., 11., 12.];
    let mut c = [f32::NAN; 4];
    let mut scratch = [0.; 6];
    sme.mul_into(2, 2, 3, &a, &b, &mut c, &mut scratch).unwrap();
    assert_eq!(c, [58., 64., 139., 154.]);

    assert_eq!(
        sme.mul_into(2, 2, 3, &a, &b, &mut c, &mut []),
        Err(ShapeMismatch)
    );
    assert_eq!(
        sme.mul_into(usize::MAX, 2, 3, &a, &b, &mut c, &mut scratch),
        Err(ShapeMismatch)
    );
    assert_eq!(c, [58., 64., 139., 154.]);

    assert!(matches!(sme.pack_a(2, 3, &a, &mut []), Err(ShapeMismatch)));
    let packed = sme.pack_a(2, 3, &a, &mut scratch).unwrap();
    sme.mul_packed_into(2, &packed, &b, &mut c).unwrap();
    assert_eq!(c, [58., 64., 139., 154.]);
    assert_eq!(
        sme.mul_packed_into(2, &packed, &b[..5], &mut c),
        Err(ShapeMismatch)
    );
    assert_eq!(c, [58., 64., 139., 154.]);
    let mut d = [f32::NAN; 2];
    sme.mul_packed_into(1, &packed, &[1., 0., 1.], &mut d)
        .unwrap();
    assert_eq!(d, [4., 10.]);

    sme.mul_into(2, 2, 0, &[], &[], &mut c, &mut []).unwrap();
    assert_eq!(c, [0.; 4]);
}

#[test]
fn sme_panel_and_rectangular_edges() {
    let Some(sme) = Sme::detect() else {
        return;
    };
    for (m, n, k) in [(8, 65, 11), (65, 8, 11), (33, 65, 35), (63, 65, 67)] {
        let a: Vec<_> = (0..m * k).map(|i| (i % 11) as f32 - 5.).collect();
        let b: Vec<_> = (0..k * n).map(|i| (i % 7) as f32 - 3.).collect();
        let mut scratch = vec![f32::NAN; m * k];
        let mut output = vec![f32::NAN; m * n + 2];
        output[0] = 101.;
        output[m * n + 1] = 202.;
        sme.mul_into(m, n, k, &a, &b, &mut output[1..m * n + 1], &mut scratch)
            .unwrap();
        for i in 0..m {
            for j in 0..n {
                let expected: f32 = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
                assert_eq!(output[1 + i * n + j], expected, "{m}x{n}x{k} at [{i},{j}]");
            }
        }
        assert_eq!((output[0], output[m * n + 1]), (101., 202.));
    }
}
