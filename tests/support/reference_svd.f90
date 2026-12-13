! Reference-only packed column-major SVD and SVD least-squares adapters.

function rust_ref_ssvd(task, m, n, nrhs, a, s, u, vh, b, rcond, rank, work, lwork, rwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float
  implicit none
  integer(c_int), value :: task, m, n, nrhs, lwork
  real(c_float), intent(inout) :: a(*),u(*),vh(*),b(*),work(*)
  real(c_float), intent(inout) :: s(*),rwork(*)
  real(c_float), value :: rcond
  integer(c_int), intent(out) :: rank
  integer(c_int) :: info
  character :: job
  rank = 0
  if (task == 2) then
    call sgelss(m, n, nrhs, a, max(1_c_int,m), b, max(1_c_int,m,n), s, rcond, rank, work, lwork, info)
  else
    job = 'N'
    if (task == 1) job = 'S'
    call sgesvd(job, job, m, n, a, max(1_c_int,m), s, u, max(1_c_int,m), vh, max(1_c_int,min(m,n)), work, lwork, info)
  endif
end function rust_ref_ssvd

function rust_ref_dsvd(task, m, n, nrhs, a, s, u, vh, b, rcond, rank, work, lwork, rwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double
  implicit none
  integer(c_int), value :: task, m, n, nrhs, lwork
  real(c_double), intent(inout) :: a(*),u(*),vh(*),b(*),work(*)
  real(c_double), intent(inout) :: s(*),rwork(*)
  real(c_double), value :: rcond
  integer(c_int), intent(out) :: rank
  integer(c_int) :: info
  character :: job
  rank = 0
  if (task == 2) then
    call dgelss(m, n, nrhs, a, max(1_c_int,m), b, max(1_c_int,m,n), s, rcond, rank, work, lwork, info)
  else
    job = 'N'
    if (task == 1) job = 'S'
    call dgesvd(job, job, m, n, a, max(1_c_int,m), s, u, max(1_c_int,m), vh, max(1_c_int,min(m,n)), work, lwork, info)
  endif
end function rust_ref_dsvd

function rust_ref_csvd(task, m, n, nrhs, a, s, u, vh, b, rcond, rank, work, lwork, rwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_float, c_float_complex
  implicit none
  integer(c_int), value :: task, m, n, nrhs, lwork
  complex(c_float_complex), intent(inout) :: a(*),u(*),vh(*),b(*),work(*)
  real(c_float), intent(inout) :: s(*),rwork(*)
  real(c_float), value :: rcond
  integer(c_int), intent(out) :: rank
  integer(c_int) :: info
  character :: job
  rank = 0
  if (task == 2) then
    call cgelss(m, n, nrhs, a, max(1_c_int,m), b, max(1_c_int,m,n), s, rcond, rank, work, lwork, rwork, info)
  else
    job = 'N'
    if (task == 1) job = 'S'
    call cgesvd(job, job, m, n, a, max(1_c_int,m), s, u, max(1_c_int,m), vh, max(1_c_int,min(m,n)), work, lwork, rwork, info)
  endif
end function rust_ref_csvd

function rust_ref_zsvd(task, m, n, nrhs, a, s, u, vh, b, rcond, rank, work, lwork, rwork) bind(C) result(info)
  use iso_c_binding, only: c_int, c_double, c_double_complex
  implicit none
  integer(c_int), value :: task, m, n, nrhs, lwork
  complex(c_double_complex), intent(inout) :: a(*),u(*),vh(*),b(*),work(*)
  real(c_double), intent(inout) :: s(*),rwork(*)
  real(c_double), value :: rcond
  integer(c_int), intent(out) :: rank
  integer(c_int) :: info
  character :: job
  rank = 0
  if (task == 2) then
    call zgelss(m, n, nrhs, a, max(1_c_int,m), b, max(1_c_int,m,n), s, rcond, rank, work, lwork, rwork, info)
  else
    job = 'N'
    if (task == 1) job = 'S'
    call zgesvd(job, job, m, n, a, max(1_c_int,m), s, u, max(1_c_int,m), vh, max(1_c_int,min(m,n)), work, lwork, rwork, info)
  endif
end function rust_ref_zsvd
