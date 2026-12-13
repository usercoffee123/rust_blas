! C ABI adapters for the structured solve differential tests.

function rust_ref_sstructured(task, uplo, n, nrhs, kl, ku, a, diag, upper, b, pivots, work, lwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_char, c_float
  implicit none
  integer(c_int), value :: task, n, nrhs, kl, ku, lwork
  character(kind=c_char), value :: uplo
  real(c_float), intent(inout) :: a(*), diag(*), upper(*), b(*), work(*)
  integer(c_int), intent(out) :: pivots(*)
  integer(c_int) :: info

  select case (task)
  case (0)
    call sgtsv(n, nrhs, a, diag, upper, b, max(1_c_int,n), info)
  case (1)
    call sgbsv(n, kl, ku, nrhs, a, 2*kl+ku+1, pivots, b, max(1_c_int,n), info)
  case (2)
    call ssysv(uplo, n, nrhs, a, max(1_c_int,n), pivots, b, max(1_c_int,n), work, lwork, info)
  case default
    info = -1
  end select
end function rust_ref_sstructured

function rust_ref_dstructured(task, uplo, n, nrhs, kl, ku, a, diag, upper, b, pivots, work, lwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_char, c_double
  implicit none
  integer(c_int), value :: task, n, nrhs, kl, ku, lwork
  character(kind=c_char), value :: uplo
  real(c_double), intent(inout) :: a(*), diag(*), upper(*), b(*), work(*)
  integer(c_int), intent(out) :: pivots(*)
  integer(c_int) :: info

  select case (task)
  case (0)
    call dgtsv(n, nrhs, a, diag, upper, b, max(1_c_int,n), info)
  case (1)
    call dgbsv(n, kl, ku, nrhs, a, 2*kl+ku+1, pivots, b, max(1_c_int,n), info)
  case (2)
    call dsysv(uplo, n, nrhs, a, max(1_c_int,n), pivots, b, max(1_c_int,n), work, lwork, info)
  case default
    info = -1
  end select
end function rust_ref_dstructured

function rust_ref_cstructured(task, uplo, n, nrhs, kl, ku, a, diag, upper, b, pivots, work, lwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_char, c_float_complex
  implicit none
  integer(c_int), value :: task, n, nrhs, kl, ku, lwork
  character(kind=c_char), value :: uplo
  complex(c_float_complex), intent(inout) :: a(*), diag(*), upper(*), b(*), work(*)
  integer(c_int), intent(out) :: pivots(*)
  integer(c_int) :: info

  select case (task)
  case (0)
    call cgtsv(n, nrhs, a, diag, upper, b, max(1_c_int,n), info)
  case (1)
    call cgbsv(n, kl, ku, nrhs, a, 2*kl+ku+1, pivots, b, max(1_c_int,n), info)
  case (2)
    call chesv(uplo, n, nrhs, a, max(1_c_int,n), pivots, b, max(1_c_int,n), work, lwork, info)
  case default
    info = -1
  end select
end function rust_ref_cstructured

function rust_ref_zstructured(task, uplo, n, nrhs, kl, ku, a, diag, upper, b, pivots, work, lwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_char, c_double_complex
  implicit none
  integer(c_int), value :: task, n, nrhs, kl, ku, lwork
  character(kind=c_char), value :: uplo
  complex(c_double_complex), intent(inout) :: a(*), diag(*), upper(*), b(*), work(*)
  integer(c_int), intent(out) :: pivots(*)
  integer(c_int) :: info

  select case (task)
  case (0)
    call zgtsv(n, nrhs, a, diag, upper, b, max(1_c_int,n), info)
  case (1)
    call zgbsv(n, kl, ku, nrhs, a, 2*kl+ku+1, pivots, b, max(1_c_int,n), info)
  case (2)
    call zhesv(uplo, n, nrhs, a, max(1_c_int,n), pivots, b, max(1_c_int,n), work, lwork, info)
  case default
    info = -1
  end select
end function rust_ref_zstructured

function rust_ref_sexpert(task, n, nrhs, a, af, ipiv, b, x, anorm, rcond, ferr, berr, work, rwork, iwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float
  implicit none
  integer(c_int), value :: task, n, nrhs
  integer(c_int), intent(in) :: ipiv(*)
  integer(c_int), intent(inout) :: iwork(*)
  real(c_float), value :: anorm
  real(c_float), intent(inout) :: rcond, ferr(*), berr(*), rwork(*)
  real(c_float), intent(inout) :: a(*), af(*), b(*), x(*), work(*)
  integer(c_int) :: info
  if (task == 0) then
    call sgecon('1', n, af, max(1_c_int,n), anorm, rcond, work, iwork, info)
  else
    call sgerfs('N', n, nrhs, a, max(1_c_int,n), af, max(1_c_int,n), ipiv, b, &
        max(1_c_int,n), x, max(1_c_int,n), ferr, berr, work, iwork, info)
  endif
end function rust_ref_sexpert

function rust_ref_dexpert(task, n, nrhs, a, af, ipiv, b, x, anorm, rcond, ferr, berr, work, rwork, iwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double
  implicit none
  integer(c_int), value :: task, n, nrhs
  integer(c_int), intent(in) :: ipiv(*)
  integer(c_int), intent(inout) :: iwork(*)
  real(c_double), value :: anorm
  real(c_double), intent(inout) :: rcond, ferr(*), berr(*), rwork(*)
  real(c_double), intent(inout) :: a(*), af(*), b(*), x(*), work(*)
  integer(c_int) :: info
  if (task == 0) then
    call dgecon('1', n, af, max(1_c_int,n), anorm, rcond, work, iwork, info)
  else
    call dgerfs('N', n, nrhs, a, max(1_c_int,n), af, max(1_c_int,n), ipiv, b, &
        max(1_c_int,n), x, max(1_c_int,n), ferr, berr, work, iwork, info)
  endif
end function rust_ref_dexpert

function rust_ref_cexpert(task, n, nrhs, a, af, ipiv, b, x, anorm, rcond, ferr, berr, work, rwork, iwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float, c_float_complex
  implicit none
  integer(c_int), value :: task, n, nrhs
  integer(c_int), intent(in) :: ipiv(*)
  integer(c_int), intent(inout) :: iwork(*)
  real(c_float), value :: anorm
  real(c_float), intent(inout) :: rcond, ferr(*), berr(*), rwork(*)
  complex(c_float_complex), intent(inout) :: a(*), af(*), b(*), x(*), work(*)
  integer(c_int) :: info
  if (task == 0) then
    call cgecon('1', n, af, max(1_c_int,n), anorm, rcond, work, rwork, info)
  else
    call cgerfs('N', n, nrhs, a, max(1_c_int,n), af, max(1_c_int,n), ipiv, b, &
        max(1_c_int,n), x, max(1_c_int,n), ferr, berr, work, rwork, info)
  endif
end function rust_ref_cexpert

function rust_ref_zexpert(task, n, nrhs, a, af, ipiv, b, x, anorm, rcond, ferr, berr, work, rwork, iwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double, c_double_complex
  implicit none
  integer(c_int), value :: task, n, nrhs
  integer(c_int), intent(in) :: ipiv(*)
  integer(c_int), intent(inout) :: iwork(*)
  real(c_double), value :: anorm
  real(c_double), intent(inout) :: rcond, ferr(*), berr(*), rwork(*)
  complex(c_double_complex), intent(inout) :: a(*), af(*), b(*), x(*), work(*)
  integer(c_int) :: info
  if (task == 0) then
    call zgecon('1', n, af, max(1_c_int,n), anorm, rcond, work, rwork, info)
  else
    call zgerfs('N', n, nrhs, a, max(1_c_int,n), af, max(1_c_int,n), ipiv, b, &
        max(1_c_int,n), x, max(1_c_int,n), ferr, berr, work, rwork, info)
  endif
end function rust_ref_zexpert
