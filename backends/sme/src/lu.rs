//! Narrow FP64 LU panels. The surrounding trailing update uses SME, but
//! pivoting and the panel arithmetic need only checked slices and fused math.
#![forbid(unsafe_code)]

pub(super) const WIDTH: usize = 32;

// Keep the four pivot columns contiguous. Applying the swaps to every column
// first lets each trailing entry stay in a register across four updates.
pub(super) fn factor(
    rows: usize,
    a: &mut [f64],
    stride: usize,
    columns: &mut [f64],
    panel: &mut [f64],
    pivots: &mut [usize],
) -> usize {
    for (i, row) in a.chunks(stride).take(rows).enumerate() {
        for (col, &value) in columns.chunks_exact_mut(rows).zip(row) {
            col[i] = value;
        }
    }
    let mut singular = WIDTH;
    for start in (0..WIDTH).step_by(4) {
        let end = start + 4;
        let mut complete = true;
        for (k, swap) in pivots.iter_mut().enumerate().take(end).skip(start) {
            let x = &columns[k * rows..][k..rows];
            // Ordered comparisons retain the first maximum, including a NaN seed.
            let mut largest = x[0].abs();
            let mut pivot = k;
            for (i, &v) in x.iter().enumerate().skip(1) {
                if v.abs() > largest {
                    largest = v.abs();
                    pivot = k + i;
                }
            }
            *swap = pivot;
            if pivot != k {
                for col in columns.chunks_exact_mut(rows) {
                    col.swap(k, pivot);
                }
            }
            let (left, block) = columns[..end * rows].split_at_mut((k + 1) * rows);
            let col = &mut left[k * rows..];
            let diag = col[k];
            if diag == 0. {
                complete = false;
                singular = singular.min(k);
                continue;
            }
            let inv = if diag.is_normal() { diag.recip() } else { 0. };
            if inv.is_normal() {
                for x in &mut col[k + 1..] {
                    *x *= inv;
                }
            } else {
                for x in &mut col[k + 1..] {
                    *x /= diag;
                }
            }
            for rhs in block.chunks_exact_mut(rows) {
                subtract_column(k, col, rhs);
            }
        }
        let (left, trailing) = columns.split_at_mut(end * rows);
        let mut cols = left[start * rows..].chunks_exact(rows);
        let [a, b, c, d] = std::array::from_fn(|_| cols.next().unwrap());
        for rhs in trailing.chunks_exact_mut(rows) {
            if !complete {
                // A zero pivot skips its update, even for nonfinite inputs.
                for (j, col) in [a, b, c, d].into_iter().enumerate() {
                    let k = start + j;
                    if col[k] != 0. {
                        subtract_column(k, col, rhs);
                    }
                }
                continue;
            }
            let x = rhs[start];
            let y = (-a[start + 1]).mul_add(x, rhs[start + 1]);
            let z = (-b[start + 2]).mul_add(y, (-a[start + 2]).mul_add(x, rhs[start + 2]));
            rhs[start + 1] = y;
            rhs[start + 2] = z;
            let w = (-c[start + 3]).mul_add(
                z,
                (-b[start + 3]).mul_add(y, (-a[start + 3]).mul_add(x, rhs[start + 3])),
            );
            rhs[start + 3] = w;
            for i in end..rows {
                let v = (-a[i]).mul_add(x, rhs[i]);
                let v = (-b[i]).mul_add(y, v);
                let v = (-c[i]).mul_add(z, v);
                rhs[i] = (-d[i]).mul_add(w, v);
            }
        }
    }
    for (i, (dst, packed)) in a
        .chunks_mut(stride)
        .zip(panel.chunks_exact_mut(WIDTH))
        .enumerate()
    {
        for (value, col) in packed.iter_mut().zip(columns.chunks_exact(rows)) {
            *value = col[i];
        }
        dst[..WIDTH].copy_from_slice(packed);
    }
    singular
}

fn subtract_column(k: usize, col: &[f64], rhs: &mut [f64]) {
    let u = rhs[k];
    for (v, &l) in rhs[k + 1..].iter_mut().zip(&col[k + 1..]) {
        *v = (-l).mul_add(u, *v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent row-major elimination, updating every column on each pivot.
    fn check(rows: usize, mut a: Vec<f64>, stride: usize) {
        let mut expected = a.clone();
        let mut first_zero = WIDTH;
        let mut swaps = [0; WIDTH];
        for k in 0..WIDTH {
            let mut pivot = k;
            for r in k + 1..rows {
                if expected[r * stride + k].abs() > expected[pivot * stride + k].abs() {
                    pivot = r;
                }
            }
            swaps[k] = pivot;
            for j in 0..WIDTH {
                expected.swap(k * stride + j, pivot * stride + j);
            }
            let diag = expected[k * stride + k];
            if diag == 0. {
                first_zero = first_zero.min(k);
                continue;
            }
            for r in k + 1..rows {
                let x = expected[r * stride + k];
                let l = if diag.is_normal() && diag.recip().is_normal() {
                    x * diag.recip()
                } else {
                    x / diag
                };
                expected[r * stride + k] = l;
                for j in k + 1..WIDTH {
                    expected[r * stride + j] =
                        (-l).mul_add(expected[k * stride + j], expected[r * stride + j]);
                }
            }
        }
        let mut panel = vec![f64::NAN; rows * WIDTH];
        let mut columns = panel.clone();
        let mut pivots = [usize::MAX; WIDTH];
        assert_eq!(
            factor(rows, &mut a, stride, &mut columns, &mut panel, &mut pivots),
            first_zero
        );
        assert_eq!(pivots, swaps);
        assert_eq!(a, expected);
        for (src, dst) in a.chunks(stride).zip(panel.chunks_exact(WIDTH)) {
            assert_eq!(&src[..WIDTH], dst);
        }
    }

    #[test]
    fn padded_tall_panels_match_row_major_elimination() {
        for rows in [32, 33, 128, 259] {
            let stride = WIDTH + 5;
            let mut a = vec![123.; (rows - 1) * stride + WIDTH];
            for (r, row) in a.chunks_mut(stride).enumerate() {
                for (j, v) in row[..WIDTH].iter_mut().enumerate() {
                    *v = ((r * 19 + j * 23 + r * j * 17) % 137) as f64 - 68.;
                }
            }
            check(rows, a.clone(), stride);
            for row in a.chunks_mut(stride) {
                row[6] = 0.;
                row[27] = 0.;
            }
            check(rows, a, stride);
        }
    }

    #[test]
    fn first_tied_pivot_and_subnormal_division() {
        let mut a = vec![0.; WIDTH * WIDTH];
        for i in 0..WIDTH {
            a[i * WIDTH + i] = 1.;
        }
        a[0] = f64::from_bits(2);
        a[WIDTH] = f64::from_bits(1);
        a[2 * WIDTH] = -a[0];
        check(WIDTH, a, WIDTH);
    }
}
