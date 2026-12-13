! ISO C binding keeps the benchmark and test code independent of the
! compiler's hidden Fortran CHARACTER length arguments.

function rust_ref_sgetrf(m, n, a, ipiv) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float
  implicit none
  integer(c_int), value :: m, n
  real(c_float), intent(inout) :: a(*)
  integer(c_int), intent(out) :: ipiv(*)
  integer(c_int) :: info

  call sgetrf(m, n, a, max(1_c_int, m), ipiv, info)
end function rust_ref_sgetrf

function rust_ref_sgetrs(trans, n, nrhs, a, ipiv, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: trans
  real(c_float), intent(in) :: a(*)
  integer(c_int), intent(in) :: ipiv(*)
  real(c_float), intent(inout) :: b(*)
  integer(c_int) :: info

  call sgetrs(trans, n, nrhs, a, max(1_c_int, n), ipiv, b, max(1_c_int, n), info)
end function rust_ref_sgetrs

function rust_ref_sgesv(n, nrhs, a, ipiv, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float
  implicit none
  integer(c_int), value :: n, nrhs
  real(c_float), intent(inout) :: a(*)
  integer(c_int), intent(out) :: ipiv(*)
  real(c_float), intent(inout) :: b(*)
  integer(c_int) :: info

  call sgesv(n, nrhs, a, max(1_c_int, n), ipiv, b, max(1_c_int, n), info)
end function rust_ref_sgesv

function rust_ref_spotrf(uplo, n, a) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float, c_char
  implicit none
  integer(c_int), value :: n
  character(kind=c_char), value :: uplo
  real(c_float), intent(inout) :: a(*)
  integer(c_int) :: info

  call spotrf(uplo, n, a, max(1_c_int, n), info)
end function rust_ref_spotrf

function rust_ref_spotrs(uplo, n, nrhs, a, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: uplo
  real(c_float), intent(in) :: a(*)
  real(c_float), intent(inout) :: b(*)
  integer(c_int) :: info

  call spotrs(uplo, n, nrhs, a, max(1_c_int, n), b, max(1_c_int, n), info)
end function rust_ref_spotrs

function rust_ref_sposv(uplo, n, nrhs, a, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: uplo
  real(c_float), intent(inout) :: a(*)
  real(c_float), intent(inout) :: b(*)
  integer(c_int) :: info

  call sposv(uplo, n, nrhs, a, max(1_c_int, n), b, max(1_c_int, n), info)
end function rust_ref_sposv

function rust_ref_dgetrf(m, n, a, ipiv) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double
  implicit none
  integer(c_int), value :: m, n
  real(c_double), intent(inout) :: a(*)
  integer(c_int), intent(out) :: ipiv(*)
  integer(c_int) :: info

  call dgetrf(m, n, a, max(1_c_int, m), ipiv, info)
end function rust_ref_dgetrf

function rust_ref_dgetrs(trans, n, nrhs, a, ipiv, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: trans
  real(c_double), intent(in) :: a(*)
  integer(c_int), intent(in) :: ipiv(*)
  real(c_double), intent(inout) :: b(*)
  integer(c_int) :: info

  call dgetrs(trans, n, nrhs, a, max(1_c_int, n), ipiv, b, max(1_c_int, n), info)
end function rust_ref_dgetrs

function rust_ref_dgesv(n, nrhs, a, ipiv, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double
  implicit none
  integer(c_int), value :: n, nrhs
  real(c_double), intent(inout) :: a(*)
  integer(c_int), intent(out) :: ipiv(*)
  real(c_double), intent(inout) :: b(*)
  integer(c_int) :: info

  call dgesv(n, nrhs, a, max(1_c_int, n), ipiv, b, max(1_c_int, n), info)
end function rust_ref_dgesv

function rust_ref_dpotrf(uplo, n, a) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double, c_char
  implicit none
  integer(c_int), value :: n
  character(kind=c_char), value :: uplo
  real(c_double), intent(inout) :: a(*)
  integer(c_int) :: info

  call dpotrf(uplo, n, a, max(1_c_int, n), info)
end function rust_ref_dpotrf

function rust_ref_dpotrs(uplo, n, nrhs, a, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: uplo
  real(c_double), intent(in) :: a(*)
  real(c_double), intent(inout) :: b(*)
  integer(c_int) :: info

  call dpotrs(uplo, n, nrhs, a, max(1_c_int, n), b, max(1_c_int, n), info)
end function rust_ref_dpotrs

function rust_ref_dposv(uplo, n, nrhs, a, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: uplo
  real(c_double), intent(inout) :: a(*)
  real(c_double), intent(inout) :: b(*)
  integer(c_int) :: info

  call dposv(uplo, n, nrhs, a, max(1_c_int, n), b, max(1_c_int, n), info)
end function rust_ref_dposv


function rust_ref_cgetrf(m, n, a, ipiv) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float_complex
  implicit none
  integer(c_int), value :: m, n
  complex(c_float_complex), intent(inout) :: a(*)
  integer(c_int), intent(out) :: ipiv(*)
  integer(c_int) :: info

  call cgetrf(m, n, a, max(1_c_int, m), ipiv, info)
end function rust_ref_cgetrf

function rust_ref_cgetrs(trans, n, nrhs, a, ipiv, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float_complex, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: trans
  complex(c_float_complex), intent(in) :: a(*)
  integer(c_int), intent(in) :: ipiv(*)
  complex(c_float_complex), intent(inout) :: b(*)
  integer(c_int) :: info

  call cgetrs(trans, n, nrhs, a, max(1_c_int, n), ipiv, b, max(1_c_int, n), info)
end function rust_ref_cgetrs

function rust_ref_cgesv(n, nrhs, a, ipiv, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float_complex
  implicit none
  integer(c_int), value :: n, nrhs
  complex(c_float_complex), intent(inout) :: a(*)
  integer(c_int), intent(out) :: ipiv(*)
  complex(c_float_complex), intent(inout) :: b(*)
  integer(c_int) :: info

  call cgesv(n, nrhs, a, max(1_c_int, n), ipiv, b, max(1_c_int, n), info)
end function rust_ref_cgesv

function rust_ref_cpotrf(uplo, n, a) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float_complex, c_char
  implicit none
  integer(c_int), value :: n
  character(kind=c_char), value :: uplo
  complex(c_float_complex), intent(inout) :: a(*)
  integer(c_int) :: info

  call cpotrf(uplo, n, a, max(1_c_int, n), info)
end function rust_ref_cpotrf

function rust_ref_cpotrs(uplo, n, nrhs, a, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float_complex, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: uplo
  complex(c_float_complex), intent(in) :: a(*)
  complex(c_float_complex), intent(inout) :: b(*)
  integer(c_int) :: info

  call cpotrs(uplo, n, nrhs, a, max(1_c_int, n), b, max(1_c_int, n), info)
end function rust_ref_cpotrs

function rust_ref_cposv(uplo, n, nrhs, a, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float_complex, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: uplo
  complex(c_float_complex), intent(inout) :: a(*)
  complex(c_float_complex), intent(inout) :: b(*)
  integer(c_int) :: info

  call cposv(uplo, n, nrhs, a, max(1_c_int, n), b, max(1_c_int, n), info)
end function rust_ref_cposv


function rust_ref_zgetrf(m, n, a, ipiv) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double_complex
  implicit none
  integer(c_int), value :: m, n
  complex(c_double_complex), intent(inout) :: a(*)
  integer(c_int), intent(out) :: ipiv(*)
  integer(c_int) :: info

  call zgetrf(m, n, a, max(1_c_int, m), ipiv, info)
end function rust_ref_zgetrf

function rust_ref_zgetrs(trans, n, nrhs, a, ipiv, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double_complex, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: trans
  complex(c_double_complex), intent(in) :: a(*)
  integer(c_int), intent(in) :: ipiv(*)
  complex(c_double_complex), intent(inout) :: b(*)
  integer(c_int) :: info

  call zgetrs(trans, n, nrhs, a, max(1_c_int, n), ipiv, b, max(1_c_int, n), info)
end function rust_ref_zgetrs

function rust_ref_zgesv(n, nrhs, a, ipiv, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double_complex
  implicit none
  integer(c_int), value :: n, nrhs
  complex(c_double_complex), intent(inout) :: a(*)
  integer(c_int), intent(out) :: ipiv(*)
  complex(c_double_complex), intent(inout) :: b(*)
  integer(c_int) :: info

  call zgesv(n, nrhs, a, max(1_c_int, n), ipiv, b, max(1_c_int, n), info)
end function rust_ref_zgesv

function rust_ref_zpotrf(uplo, n, a) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double_complex, c_char
  implicit none
  integer(c_int), value :: n
  character(kind=c_char), value :: uplo
  complex(c_double_complex), intent(inout) :: a(*)
  integer(c_int) :: info

  call zpotrf(uplo, n, a, max(1_c_int, n), info)
end function rust_ref_zpotrf

function rust_ref_zpotrs(uplo, n, nrhs, a, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double_complex, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: uplo
  complex(c_double_complex), intent(in) :: a(*)
  complex(c_double_complex), intent(inout) :: b(*)
  integer(c_int) :: info

  call zpotrs(uplo, n, nrhs, a, max(1_c_int, n), b, max(1_c_int, n), info)
end function rust_ref_zpotrs

function rust_ref_zposv(uplo, n, nrhs, a, b) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double_complex, c_char
  implicit none
  integer(c_int), value :: n, nrhs
  character(kind=c_char), value :: uplo
  complex(c_double_complex), intent(inout) :: a(*)
  complex(c_double_complex), intent(inout) :: b(*)
  integer(c_int) :: info

  call zposv(uplo, n, nrhs, a, max(1_c_int, n), b, max(1_c_int, n), info)
end function rust_ref_zposv
