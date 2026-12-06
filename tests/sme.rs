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

    sme.mul_into(2, 2, 0, &[], &[], &mut c, &mut []).unwrap();
    assert_eq!(c, [0.; 4]);
}
