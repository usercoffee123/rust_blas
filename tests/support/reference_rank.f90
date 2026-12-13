! C ABI for the reference-only pivoted QR and rank-revealing solver.

function rust_ref_srank(solve, m, n, nrhs, a, jpvt, tau, b, rcond, rank, work, lwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float
  implicit none
  integer(c_int), value :: solve, m, n, nrhs, lwork
  real(c_float), value :: rcond
  integer(c_int), intent(inout) :: jpvt(*)
  integer(c_int), intent(out) :: rank
  real(c_float), intent(inout) :: a(*), tau(*), b(*), work(*)
  integer(c_int) :: info

  if (solve == 1) then
    call sgelsy(m, n, nrhs, a, max(1_c_int, m), b, max(1_c_int, m, n), jpvt, rcond, rank, work, lwork, info)
  else
    rank = 0
    call sgeqp3(m, n, a, max(1_c_int, m), jpvt, tau, work, lwork, info)
  end if
end function rust_ref_srank

function rust_ref_drank(solve, m, n, nrhs, a, jpvt, tau, b, rcond, rank, work, lwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double
  implicit none
  integer(c_int), value :: solve, m, n, nrhs, lwork
  real(c_double), value :: rcond
  integer(c_int), intent(inout) :: jpvt(*)
  integer(c_int), intent(out) :: rank
  real(c_double), intent(inout) :: a(*), tau(*), b(*), work(*)
  integer(c_int) :: info

  if (solve == 1) then
    call dgelsy(m, n, nrhs, a, max(1_c_int, m), b, max(1_c_int, m, n), jpvt, rcond, rank, work, lwork, info)
  else
    rank = 0
    call dgeqp3(m, n, a, max(1_c_int, m), jpvt, tau, work, lwork, info)
  end if
end function rust_ref_drank
