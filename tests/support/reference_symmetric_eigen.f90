! C ABI adapters for the four Reference LAPACK symmetric eigen drivers.
function rust_ref_ssyev(job, uplo, n, a, w, work, lwork) bind(C) result(info)
  use iso_c_binding, only: c_char, c_int, c_float
  implicit none
  character(kind=c_char), value :: job, uplo
  integer(c_int), value :: n, lwork
  real(c_float), intent(inout) :: a(*), work(*)
  real(c_float), intent(out) :: w(*)
  integer(c_int) :: info

  call ssyev(job, uplo, n, a, max(1_c_int, n), w, work, lwork, info)
end function rust_ref_ssyev

function rust_ref_dsyev(job, uplo, n, a, w, work, lwork) bind(C) result(info)
  use iso_c_binding, only: c_char, c_int, c_double
  implicit none
  character(kind=c_char), value :: job, uplo
  integer(c_int), value :: n, lwork
  real(c_double), intent(inout) :: a(*), work(*)
  real(c_double), intent(out) :: w(*)
  integer(c_int) :: info

  call dsyev(job, uplo, n, a, max(1_c_int, n), w, work, lwork, info)
end function rust_ref_dsyev

function rust_ref_cheev(job, uplo, n, a, w, work, lwork, rwork) bind(C) result(info)
  use iso_c_binding, only: c_char, c_int, c_float, c_float_complex
  implicit none
  character(kind=c_char), value :: job, uplo
  integer(c_int), value :: n, lwork
  complex(c_float_complex), intent(inout) :: a(*), work(*)
  real(c_float), intent(out) :: w(*), rwork(*)
  integer(c_int) :: info

  call cheev(job, uplo, n, a, max(1_c_int, n), w, work, lwork, rwork, info)
end function rust_ref_cheev

function rust_ref_zheev(job, uplo, n, a, w, work, lwork, rwork) bind(C) result(info)
  use iso_c_binding, only: c_char, c_int, c_double, c_double_complex
  implicit none
  character(kind=c_char), value :: job, uplo
  integer(c_int), value :: n, lwork
  complex(c_double_complex), intent(inout) :: a(*), work(*)
  real(c_double), intent(out) :: w(*), rwork(*)
  integer(c_int) :: info

  call zheev(job, uplo, n, a, max(1_c_int, n), w, work, lwork, rwork, info)
end function rust_ref_zheev
