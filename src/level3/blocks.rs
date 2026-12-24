//! Backend dispatch shared by blocked BLAS and LAPACK operations.

use super::gemm_checked;
use crate::{
    ops::GemmSize, Diagonal, GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef,
    MatrixScalar, Transpose,
};

// Blocked BLAS and LAPACK operations can share one backend and its packing space.
pub(crate) struct BlockGemm<'a> {
    pub(super) workspace: Option<&'a mut GemmWorkspace>,
    pub(super) used_sme: bool,
    used_custom: bool,
}

impl<'a> BlockGemm<'a> {
    pub(crate) fn new(workspace: Option<&'a mut GemmWorkspace>) -> Self {
        Self {
            workspace,
            used_sme: false,
            used_custom: false,
        }
    }

    pub(crate) fn used_sme(&self) -> bool {
        self.used_sme
    }

    pub(super) fn used_acceleration(&self) -> bool {
        self.used_sme || self.used_custom
    }

    pub(super) fn record_backend(&mut self, backend: GemmBackend) {
        self.used_sme |= backend == GemmBackend::Sme;
        self.used_custom |= matches!(backend, GemmBackend::Custom(_));
    }

    pub(super) fn native(&self) -> bool {
        self.workspace
            .as_deref()
            .is_some_and(GemmWorkspace::prefers_packed_level3)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_lu_columns<T: MatrixScalar>(
        &mut self,
        a: &mut MatrixMut<'_, T>,
        pivots: &mut [usize],
        panel: &mut [T],
    ) -> Option<usize> {
        T::workspace_lu_columns(self.workspace.as_deref_mut()?, a, pivots, panel)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_lu_packed<T: MatrixScalar>(
        &mut self,
        diagonal: MatrixRef<'_, T>,
        left: MatrixRef<'_, T>,
        upper: &mut MatrixMut<'_, T>,
        trailing: &mut MatrixMut<'_, T>,
    ) -> bool {
        let used = self.workspace.as_deref_mut().is_some_and(|workspace| {
            T::workspace_lu_packed(workspace, diagonal, left, upper, trailing)
        });
        self.used_sme |= used;
        used
    }

    pub(crate) fn multiply<T: MatrixScalar>(
        &mut self,
        alpha: T,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        op_b: Transpose,
        beta: T,
        out: MatrixMut<'_, T>,
    ) {
        let size = GemmSize {
            m: a.rows(),
            n: out.cols(),
            k: a.cols(),
        };
        let options = GemmOptions {
            alpha,
            beta,
            op_a: Transpose::None,
            op_b,
        };
        if let Some(workspace) = &mut self.workspace {
            let backend = workspace.mul_mat_checked(size, a, b, out, options);
            self.record_backend(backend);
        } else {
            gemm_checked(size, a, b, out, options);
        }
    }

    pub(crate) fn try_solve_lower<T: MatrixScalar>(
        &mut self,
        a: MatrixRef<'_, T>,
        diagonal: Diagonal,
        b: &mut MatrixMut<'_, T>,
        transposed: bool,
    ) -> bool {
        #[cfg(feature = "sme2-gemm")]
        if self.workspace.as_deref_mut().is_some_and(|workspace| {
            T::workspace_lower_solve(workspace, a, diagonal, b, transposed)
        }) {
            self.used_sme = true;
            return true;
        }
        #[cfg(not(feature = "sme2-gemm"))]
        let _ = (a, diagonal, b, transposed);
        false
    }
}
