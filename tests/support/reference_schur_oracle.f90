! C ABI for an independent complex-double eigenvalue oracle.
function rust_ref_zspectrum(task, n, a, b, alpha, beta, left, right, work, lwork, rwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double, c_double_complex
  implicit none
  integer(c_int), value :: task, n, lwork
  complex(c_double_complex), intent(inout) :: a(*), b(*), alpha(*), beta(*), left(*), right(*), work(*)
  real(c_double), intent(inout) :: rwork(*)
  integer(c_int) :: info, ld, sdim
  logical, external :: rust_select_zgees, rust_select_zgges
  logical :: bwork(1)
  ld = max(1_c_int, n)
  select case (task)
  case (0)
    call zgeev('N', 'N', n, a, ld, alpha, left, 1, right, 1, work, lwork, rwork, info)
  case (1)
    call zggev('N', 'N', n, a, ld, b, ld, alpha, beta, left, 1, right, 1, work, lwork, rwork, info)
  case (2)
    call zgeev('V', 'V', n, a, ld, alpha, left, ld, right, ld, work, lwork, rwork, info)
  case (3)
    call zggev('V', 'V', n, a, ld, b, ld, alpha, beta, left, ld, right, ld, work, lwork, rwork, info)
  case (4)
    call zgees('V', 'N', rust_select_zgees, n, a, ld, sdim, alpha, right, ld, work, lwork, rwork, bwork, info)
  case (5)
    call zgges('V', 'V', 'N', rust_select_zgges, n, a, ld, b, ld, sdim, alpha, beta, left, ld, right, ld, &
        work, lwork, rwork, bwork, info)
  case default
    info = -1
  end select
end function rust_ref_zspectrum

logical function rust_select_zgees(alpha)
  use iso_c_binding, only: c_double_complex
  implicit none
  complex(c_double_complex), intent(in) :: alpha
  rust_select_zgees = .false.
end function rust_select_zgees

logical function rust_select_zgges(alpha, beta)
  use iso_c_binding, only: c_double_complex
  implicit none
  complex(c_double_complex), intent(in) :: alpha, beta
  rust_select_zgges = .false.
end function rust_select_zgges
