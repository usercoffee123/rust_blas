! C ABI for the reference-only QR oracle. Workspace is supplied by Rust.

function rust_ref_sqr(task, side, trans, m, n, k, a, lda, tau, b, ldb, work, lwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float, c_char
  implicit none
  integer(c_int), value :: task, m, n, k, lda, ldb, lwork
  character(kind=c_char), value :: side, trans
  real(c_float), intent(inout) :: a(*), tau(*), b(*), work(*)
  integer(c_int) :: info

  select case (task)
    case (0)
      call sgeqrf(m, n, a, lda, tau, work, lwork, info)
    case (1)
      call sorgqr(m, n, k, a, lda, tau, work, lwork, info)
    case (2)
      call sormqr(side, trans, m, n, k, a, lda, tau, b, ldb, work, lwork, info)
    case (3)
      call sgels(trans, m, n, k, a, lda, b, ldb, work, lwork, info)
    case default
      info = -1
  end select
end function rust_ref_sqr

function rust_ref_dqr(task, side, trans, m, n, k, a, lda, tau, b, ldb, work, lwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double, c_char
  implicit none
  integer(c_int), value :: task, m, n, k, lda, ldb, lwork
  character(kind=c_char), value :: side, trans
  real(c_double), intent(inout) :: a(*), tau(*), b(*), work(*)
  integer(c_int) :: info

  select case (task)
    case (0)
      call dgeqrf(m, n, a, lda, tau, work, lwork, info)
    case (1)
      call dorgqr(m, n, k, a, lda, tau, work, lwork, info)
    case (2)
      call dormqr(side, trans, m, n, k, a, lda, tau, b, ldb, work, lwork, info)
    case (3)
      call dgels(trans, m, n, k, a, lda, b, ldb, work, lwork, info)
    case default
      info = -1
  end select
end function rust_ref_dqr
