! C ABI adapters for the reference-only complex QR oracle.

function rust_ref_cqr_full(task, side, trans, m, n, k, a, lda, tau, b, ldb, jpvt, &
    rcond, rank, work, lwork, rwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_char, c_float_complex, c_float
  implicit none
  integer(c_int), value :: task, m, n, k, lda, ldb, lwork
  character(kind=c_char), value :: side, trans
  real(c_float), value :: rcond
  integer(c_int), intent(inout) :: jpvt(*)
  integer(c_int), intent(out) :: rank
  complex(c_float_complex), intent(inout) :: a(*), tau(*), b(*), work(*)
  real(c_float), intent(inout) :: rwork(*)
  integer(c_int) :: info

  rank = 0
  select case (task)
    case (0)
      call cgeqrf(m, n, a, lda, tau, work, lwork, info)
    case (1)
      call cungqr(m, n, k, a, lda, tau, work, lwork, info)
    case (2)
      call cunmqr(side, trans, m, n, k, a, lda, tau, b, ldb, work, lwork, info)
    case (3)
      call cgels(trans, m, n, k, a, lda, b, ldb, work, lwork, info)
    case (4)
      call cgeqp3(m, n, a, lda, jpvt, tau, work, lwork, rwork, info)
    case (5)
      call cgelsy(m, n, k, a, lda, b, ldb, jpvt, rcond, rank, work, lwork, rwork, info)
    case default
      info = -1
  end select
end function rust_ref_cqr_full


function rust_ref_zqr_full(task, side, trans, m, n, k, a, lda, tau, b, ldb, jpvt, &
    rcond, rank, work, lwork, rwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_char, c_double_complex, c_double
  implicit none
  integer(c_int), value :: task, m, n, k, lda, ldb, lwork
  character(kind=c_char), value :: side, trans
  real(c_double), value :: rcond
  integer(c_int), intent(inout) :: jpvt(*)
  integer(c_int), intent(out) :: rank
  complex(c_double_complex), intent(inout) :: a(*), tau(*), b(*), work(*)
  real(c_double), intent(inout) :: rwork(*)
  integer(c_int) :: info

  rank = 0
  select case (task)
    case (0)
      call zgeqrf(m, n, a, lda, tau, work, lwork, info)
    case (1)
      call zungqr(m, n, k, a, lda, tau, work, lwork, info)
    case (2)
      call zunmqr(side, trans, m, n, k, a, lda, tau, b, ldb, work, lwork, info)
    case (3)
      call zgels(trans, m, n, k, a, lda, b, ldb, work, lwork, info)
    case (4)
      call zgeqp3(m, n, a, lda, jpvt, tau, work, lwork, rwork, info)
    case (5)
      call zgelsy(m, n, k, a, lda, b, ldb, jpvt, rcond, rank, work, lwork, rwork, info)
    case default
      info = -1
  end select
end function rust_ref_zqr_full
