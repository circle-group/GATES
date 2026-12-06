import warnings
import numpy as np

import scipy.sparse.linalg as sclin

import torch

from ifs_svd import util
from ifs_svd.util.typing import *

__all__ = ["MVPOperator", "MatrixMVPOperator", "IdentityMVPOperator", "ListSumMVPOperator"]


def _adjoint_shape(shape: torch.Size) -> torch.Size:
    assert len(shape) >= 2
    return torch.Size((*shape[:-2], shape[-1], shape[-2]))


class MVPOperator:
    """
    Common interface for performing matrix vector products,
    following scipy.sparse.linalg.LinearOperator semantics

    Many iterative methods (e.g. cg, gmres) do not need to know the
    individual entries of a matrix to solve a linear system A@x=b.
    Such solvers only require the computation of matrix vector
    products, A@v where v is a dense vector.  This class serves as
    an abstract interface between iterative solvers and matrix-like
    objects.

    To construct a concrete MVPOperator, either pass appropriate
    callables to the constructor of this class, or subclass it.

    A subclass must implement either one of the methods ``_matvec``
    and ``_matmat``, and the attributes/properties ``M``, ``N`` (pair of
    integers) and ``dtype`` (may be None). It may call the ``__init__``
    on this class to have these attributes validated. Implementing
    ``_matvec`` automatically implements ``_matmat`` (using a naive
    algorithm) and vice-versa. It will be expected that the operator
    effectively follows the shape (..., M, N).

    Optionally, a subclass may implement ``_rmatvec``, ``_rmatmat``,
    or ``_adjoint`` to implement the Hermitian adjoint (conjugate transpose).
    As with ``_matvec`` and ``_matmat``, implementing either ``_rmatvec``,
    ``_rmatmat``, or``_adjoint`` implements the other automatically.
    Implementing ``_adjoint`` is preferable; ``_rmatvec`` and ``_rmatmat``
    are mostly there for backwards compatibility.

    If the operator is marked as ``hermitian``, and ``_adjoint`` is not implemented,
    it will be automatically implemented using ``_matvec`` and ``_matmat``.
    Specified ``_rmatvec`` or ``_rmatmat`` will ignored unless ``_adjoint`` is
    implemented to use them explicitly. Note that this doesn't check if the operator
    is actually Hermitian or not. If the operator is marked as Hermitian,
    it is expected that ``M`` == ``N``.

    Parameters
    ----------
    M : int
        Second-to-last non-batch dimension of the operator, in (..., M, N)
    N : int
        Last non-batch dimension of the operator, in (..., M, N)
    matvec : callable f(v), optional
        Returns returns A @ v.
    rmatvec : callable f(v), optional
        Returns A^H @ v, where A^H is the conjugate transpose of A.
    matmat : callable f(V), optional
        Returns A @ V, where V is a dense matrix with dimensions (N, K).
    rmatmat : callable f(V), optional
        Returns A^H @ V, where V is a dense matrix with dimensions (M, K).
    hermitian : bool, optional
        Whether the operator is Hermitian, i.e. A^H = A, by default False.
    dtype : dtype, optional
        Data type of the linear operator, by default None.

    Attributes
    ----------
    args : tuple
        For linear operators describing products etc. of other linear
        operators, the operands of the binary operation.

    Notes
    -----
    MVPOperator instances can also be multiplied, added with each
    other, exponentiated, and composed with each other, all lazily:
    the result of these operations is always a new, composite MVPOperator,
    that defers linear operations to the original operators and combines the results.
    """

    def __new__(cls, *args, **kwargs):
        if cls is MVPOperator:
            # Operate as _CustomMVPOperator factory.
            return super().__new__(_CustomMVPOperator)
        else:
            obj = super().__new__(cls)

            if (
                type(obj)._matvec == MVPOperator._matvec
                and type(obj)._matmat == MVPOperator._matmat
            ):
                warnings.warn(
                    "MVPOperator subclass should implement"
                    " at least one of _matvec and _matmat.",
                    category=RuntimeWarning,
                    stacklevel=2,
                )

            return obj

    def __init__(
        self,
        shape: torch.Size,
        hermitian: bool = False,
        dtype: Optional[torch.dtype] = None,
        device: Optional[Device] = None,
    ):
        assert len(shape) >= 2, f"The provided shape must be at least 2 dimensional"
        assert (
            shape[-2] == shape[-1] or not hermitian
        ), f"Hermitian MVP Operator must have same M and N dimension, found {shape[-2]} != {shape[-1]}"

        self.shape = shape
        self.hermitian = hermitian
        self.dtype = dtype
        self.device = device

    def size(self, dim=None):
        if dim is None:
            return self.shape
        assert 0 <= dim < len(self.shape)
        return self.shape[dim]

    def _matmat(self, X: Float[Tensor, "... N K"]) -> Float[Tensor, "... M K"]:
        """Default matrix-matrix multiplication handler.

        Falls back on the user-defined _matvec method, so defining that will
        define matrix multiplication (though in a very suboptimal way).
        """

        return torch.stack([self.matvec(X[..., i]) for i in range(X.shape[-1])], dim=-1)

    def _matvec(self, x: Float[Tensor, "... N"]) -> Float[Tensor, "... M"]:
        """Default matrix-vector multiplication handler.

        This default implementation falls back on _matmat, so defining that
        will define matrix-vector multiplication as well.
        """

        return self.matmat(x.unsqueeze(-1)).squeeze(-1)

    def matvec(self, x: Float[Tensor, "... N"]) -> Float[Tensor, "... M"]:
        """Matrix-vector multiplication.

        Performs the operation y = A @ x where A is an (..., M, N) mvp
        operator and x is a (..., N) tensor.

        Parameters
        ----------
        x : Tensor
            Input tensor of shape (..., N).

        Returns
        -------
        y : Tensor
            Output tensor of shape (..., M)

        Notes
        -----
        This matvec wraps the user-specified matvec routine or overridden
        _matvec method to ensure that x has the correct shape.
        """
        N = self.shape[-1]
        assert (
            x.shape[-1] == N
        ), f"Excepted input vector of shape (..., N), found {x.shape}"
        return self._matvec(x)

    def rmatvec(self, x: Float[Tensor, "... M"]) -> Float[Tensor, "... N"]:
        """Adjoint matrix-vector multiplication.

        Performs the operation y = A^H @ x where A is an (..., M, N) mvp
        operator and x is a (..., M) tensor.

        Parameters
        ----------
        x : Tensor
            Input tensor of shape (..., M).

        Returns
        -------
        y : Tensor
            Output tensor of shape (..., N)

        Notes
        -----
        This rmatvec wraps the user-specified rmatvec routine or overridden
        _rmatvec method to ensure that x has the correct shape.
        """
        M = self.shape[-2]
        assert (
            x.shape[-1] == M
        ), f"Excepted input vector of shape (..., M), found {x.shape}"
        return self._rmatvec(x)

    def _rmatvec(self, x: Float[Tensor, "... M"]) -> Float[Tensor, "... N"]:
        """Default implementation of _rmatvec; defers to adjoint."""
        if type(self)._adjoint == MVPOperator._adjoint and not self.hermitian:
            # _adjoint not overridden, prevent infinite recursion
            if (
                hasattr(self, "_rmatmat")
                and type(self)._rmatmat != MVPOperator._rmatmat
            ):
                # Try to use _rmatmat as a fallback
                return self._rmatmat(x.unsqueeze(-2)).squeeze(-2)
            raise NotImplementedError
        else:
            return self.H.matvec(x)

    def matmat(self, X: Float[Tensor, "... N K"]) -> Float[Tensor, "... M K"]:
        """Matrix-matrix multiplication.

        Performs the operation y = A @ X where A is an (..., M, N) mvp
        operator and X is a (..., N, K) tensor.

        Parameters
        ----------
        X : Tensor
            Input tensor of shape (..., N, K).

        Returns
        -------
        Y : Tensor
            Output tensor of shape (..., M, K)

        Notes
        -----
        This matmat wraps any user-specified matmat routine or overridden
        _matmat method to ensure that X has the correct shape.
        """
        N = self.shape[-1]
        assert (
            len(X.shape) >= 2
        ), f"Expected at least 2d input tensor, found {len(X.shape)}"
        assert (
            X.shape[-2] == N
        ), f"Excepted input vector of shape (..., {N}, K), found {X.shape}"

        return self._matmat(X)

    def rmatmat(self, X: Float[Tensor, "... M K"]) -> Float[Tensor, "... M K"]:
        """Adjoint matrix-matrix multiplication.

        Performs the operation y = A^H @ x where A is an (..., M, N) mvp
        operator and X is a (..., M, K) tensor.

        Parameters
        ----------
        X : Tensor
            Input tensor of shape (..., M, K).

        Returns
        -------
        Y : Tensor
            Output tensor of shape (..., N, K)

        Notes
        -----
        This rmatmat wraps any user-specified rmatmat routine or overridden
        _rmatmat method to ensure that X has the correct shape.
        """
        M = self.shape[-2]
        assert (
            len(X.shape) >= 2
        ), f"Expected at least 2d input tensor, found {len(X.shape)}"
        assert (
            X.shape[-2] == M or X.shape[-2] == 1
        ), f"Excepted input vector of shape (..., {M}, K), found {X.shape}"

        return self._rmatmat(X)

    def _rmatmat(self, X: Float[Tensor, "... M K"]) -> Float[Tensor, "... M K"]:
        """Default implementation of _rmatmat defers to rmatvec or adjoint."""
        if type(self)._adjoint == MVPOperator._adjoint and not self.hermitian:
            return torch.stack(
                [self.rmatvec(X[..., i]) for i in range(X.shape[-1])], dim=-1
            )
        else:
            return self.H.matmat(X)

    def __call__(self, x: Union[Tensor, "MVPOperator"]) -> Union[Tensor, "MVPOperator"]:
        return self @ x

    def __mul__(self, x: Union[Tensor, "MVPOperator"]) -> Union[Tensor, "MVPOperator"]:
        return self.dot(x)

    def __truediv__(self, other: Union[Tensor, Number]) -> "MVPOperator":
        assert util.isscalar(other), "Can only divide a linear operator by a scalar."

        return _ScaledMVPOperator(self, 1.0 / other)

    def dot(self, x: Tensor) -> Union[Tensor, "MVPOperator"]:
        """Matrix-matrix or matrix-vector multiplication.

        Parameters
        ----------
        x : Tensor
            Input tensor representing a vector or a matrix

        Returns
        -------
        Ax : Tensor
            Tensor (depending on the shape of x) that represents
            the result of applying this linear operator on x.

        """
        if isinstance(x, MVPOperator):
            return _ProductMVPOperator(self, x)
        elif util.isscalar(x):
            return _ScaledMVPOperator(self, x)

        N = self.shape[-1]
        dim = len(self.shape)
        if len(x.shape) == dim and x.shape[-2] == N:
            return self.matmat(x)
        elif len(x.shape) == dim - 1 and x.shape[-1] == N:
            return self.matvec(x)
        else:
            raise ValueError(
                f"Unknown tensor shape for MVPOperator in dot, found: {x.shape} of dim {len(x.shape)}, expected dim {dim-1} or {dim}"
            )

    def __matmul__(
        self, other: Union[Tensor, "MVPOperator"]
    ) -> Union[Tensor, "MVPOperator"]:
        if util.isscalar(other):
            raise ValueError("Scalar operands are not allowed, " "use '*' instead")
        return self.__mul__(other)

    def __rmatmul__(
        self, other: Union[Tensor, "MVPOperator"]
    ) -> Union[Tensor, "MVPOperator"]:
        if util.isscalar(other):
            raise ValueError("Scalar operands are not allowed, " "use '*' instead")
        return self.__rmul__(other)

    def __rmul__(
        self, x: Union[Tensor, Number, "MVPOperator"]
    ) -> Union[Tensor, "MVPOperator"]:
        if util.isscalar(x):
            return _ScaledMVPOperator(self, x)
        else:
            return self._rdot(x)

    def _rdot(self, x: Union[Tensor, "MVPOperator"]) -> Union[Tensor, "MVPOperator"]:
        """Matrix-matrix or matrix-vector multiplication from the right.

        Parameters
        ----------
        x : Tensor
            Input tensor representing a vector or a matrix

        Returns
        -------
        xA : Tensor
            Tensor (depending on the shape of x) that represents
            the result of applying this linear operator on x from the right.

        Notes
        -----
        This is copied from dot to implement right multiplication.
        """
        if isinstance(x, MVPOperator):
            return _ProductMVPOperator(x, self)
        elif util.isscalar(x):
            return _ScaledMVPOperator(self, x)

        M = self.shape[-2]
        dim = len(self.shape)
        # We use transpose instead of rmatvec/rmatmat to avoid
        # unnecessary complex conjugation if possible.
        if len(x.shape) == dim and x.shape[-1] == M:
            return self.T.matmat(x.mT).mT
        elif len(x.shape) == dim - 1 and x.shape[-1] == M:
            return self.T.matvec(x)
        else:
            raise ValueError(
                f"Unknown tensor shape for MVPOperator in _rdot, found: {x.shape} of dim {len(x.shape)}, expected dim {dim-1} or {dim}"
            )

    def __pow__(self, p):
        if util.isscalar(p):
            return _PowerMVPOperator(self, p)
        else:
            return NotImplemented

    def __add__(self, x: Union[Tensor, "MVPOperator"]) -> "MVPOperator":
        if isinstance(x, MVPOperator):
            return _SumMVPOperator(self, x)
        elif isinstance(x, Tensor):
            return _SumMVPOperator(self, MatrixMVPOperator(x))
        else:
            return NotImplemented

    def __neg__(self) -> "MVPOperator":
        return _ScaledMVPOperator(self, -1)

    def __sub__(self, x: Union[Tensor, "MVPOperator"]) -> "MVPOperator":
        return self.__add__(-x)

    def __repr__(self):
        M, N = self.shape
        if self.dtype is None:
            dt = "unspecified dtype"
        else:
            dt = "dtype=" + str(self.dtype)

        return "<%dx%d %s with %s>" % (M, N, self.__class__.__name__, dt)

    def adjoint(self) -> "MVPOperator":
        """Hermitian adjoint.

        Returns the Hermitian adjoint of self, aka the Hermitian
        conjugate or Hermitian transpose. For a complex matrix, the
        Hermitian adjoint is equal to the conjugate transpose.

        Can be abbreviated self.H instead of self.adjoint().

        Returns
        -------
        A_H : LinearOperator
            Hermitian adjoint of self.
        """
        return self._adjoint()

    H = property(adjoint)
    mH = property(adjoint)

    def transpose(self) -> "MVPOperator":
        """Transpose this linear operator.

        Returns a LinearOperator that represents the transpose of this one.
        Can be abbreviated self.T instead of self.transpose().
        """
        return self._transpose()

    T = property(transpose)
    mT = property(transpose)

    def _adjoint(self):
        """Default implementation of _adjoint; defers to rmatvec."""
        if self.hermitian:
            return self
        return _AdjointMVPOperator(self)

    def _transpose(self):
        """Default implementation of _transpose; defers to rmatvec + conj"""
        if self.hermitian:
            return self
        return _TransposedMVPOperator(self)

    def __repr__(self):
        hermitian = f", hermitian" if self.hermitian else ""
        dtype = f", dtype={self.dtype!r}" if self.dtype is not None else ""
        device = f", device={self.device!r}" if self.device is not None else ""
        return f"MVPOperator(shape={self.shape!r}{hermitian}{dtype}{device})"

    def to_scipy_operator(self, dtype=None):
        return ScipyMVPOperator(self, dtype=dtype)


class _CustomMVPOperator(MVPOperator):
    """Linear operator defined in terms of user-specified operations."""

    def __init__(
        self,
        shape,
        matvec=None,
        rmatvec=None,
        matmat=None,
        hermitian=False,
        dtype=None,
        device=None,
        rmatmat=None,
    ):
        super().__init__(shape, hermitian=hermitian, dtype=dtype, device=device)

        self.args = ()

        self.__matvec_impl = matvec
        self.__rmatvec_impl = rmatvec
        self.__rmatmat_impl = rmatmat
        self.__matmat_impl = matmat

    def _matmat(self, X):
        if self.__matmat_impl is not None:
            return self.__matmat_impl(X)
        else:
            return super()._matmat(X)

    def _matvec(self, x):
        if self.__matvec_impl is not None:
            return self.__matvec_impl(x)
        else:
            return super()._matvec(x)

    def _rmatvec(self, x):
        func = self.__rmatvec_impl
        if func is None:
            if self.hermitian:
                return super()._rmatvec(x)
            raise NotImplementedError("rmatvec is not defined")
        return self.__rmatvec_impl(x)

    def _rmatmat(self, X):
        if self.__rmatmat_impl is not None:
            return self.__rmatmat_impl(X)
        else:
            return super()._rmatmat(X)

    def _adjoint(self):
        if self.hermitian:
            return self
        return _CustomMVPOperator(
            _adjoint_shape(self.shape),
            matvec=self.__rmatvec_impl,
            rmatvec=self.__matvec_impl,
            matmat=self.__rmatmat_impl,
            rmatmat=self.__matmat_impl,
            hermitian=self.hermitian,
            dtype=self.dtype,
        )


class _AdjointMVPOperator(MVPOperator):
    """Adjoint of arbitrary Linear Operator"""

    def __init__(self, A: MVPOperator):
        shape = _adjoint_shape(A.shape)
        super().__init__(shape, hermitian=A.hermitian, dtype=A.dtype, device=A.device)
        self.A = A
        self.args = (A,)

    def _matvec(self, x):
        return self.A._rmatvec(x)

    def _rmatvec(self, x):
        return self.A._matvec(x)

    def _matmat(self, x):
        return self.A._rmatmat(x)

    def _rmatmat(self, x):
        return self.A._matmat(x)

    def __repr__(self):
        return f"{self.A}^H"


class _TransposedMVPOperator(MVPOperator):
    """Transposition of arbitrary Linear Operator"""

    def __init__(self, A: MVPOperator):
        shape = _adjoint_shape(A.shape)
        super().__init__(shape, hermitian=A.hermitian, dtype=A.dtype, device=A.device)
        self.A = A
        self.args = (A,)

    def _matvec(self, x):
        # torch.conj is no-op on real matrices
        return torch.conj(self.A._rmatvec(torch.conj(x)))

    def _rmatvec(self, x):
        # torch.conj is no-op on real matrices
        return torch.conj(self.A._matvec(torch.conj(x)))

    def _matmat(self, x):
        # torch.conj is no-op on real matrices
        return torch.conj(self.A._rmatmat(torch.conj(x)))

    def _rmatmat(self, x):
        # torch.conj is no-op on real matrices
        return torch.conj(self.A._matmat(torch.conj(x)))

    def __repr__(self):
        return f"{self.A!r}^T"


def get_dtype(A, B):
    if A.dtype is None:
        return B.dtype
    elif B.dtype is None:
        return A.dtype
    else:
        return torch.promote_types(A.dtype, B.dtype)


class _SumMVPOperator(MVPOperator):
    def __init__(self, A, B):
        if not isinstance(A, MVPOperator) or not isinstance(B, MVPOperator):
            raise ValueError("both operands have to be a MVPOperator")
        if A.shape != B.shape:
            raise ValueError(f"cannot add {A} and {B}: shape mismatch")
        if A.device != B.device:
            raise ValueError(f"cannot add {A} and {B}: device mismatch")
        self.args = (A, B)
        hermitian = A.hermitian and B.hermitian
        super().__init__(
            A.shape, hermitian=hermitian, dtype=get_dtype(A, B), device=A.device
        )

    def _matvec(self, x):
        return self.args[0].matvec(x) + self.args[1].matvec(x)

    def _rmatvec(self, x):
        return self.args[0].rmatvec(x) + self.args[1].rmatvec(x)

    def _rmatmat(self, x):
        return self.args[0].rmatmat(x) + self.args[1].rmatmat(x)

    def _matmat(self, x):
        return self.args[0].matmat(x) + self.args[1].matmat(x)

    def _adjoint(self):
        A, B = self.args
        return A.H + B.H

    def __repr__(self):
        return f"{self.args[0]!r} + {self.args[1]!r}"


class _ProductMVPOperator(MVPOperator):
    def __init__(self, A, B):
        if not isinstance(A, MVPOperator) or not isinstance(B, MVPOperator):
            raise ValueError("both operands have to be a MVPOperator")
        assert (
            A.shape[:-2] == B.shape[:-2]
        ), "Product operator requires same batch dimension shape"  # (maybe only for now)
        if A.shape[-1] != B.shape[-2]:
            raise ValueError(f"cannot multiply {A} and {B}: shape mismatch")
        if A.device != B.device:
            raise ValueError(f"cannot multiply {A} and {B}: device mismatch")
        hermitian = False  # We cannot guarantee this unless we know that A, B commute, i.e, AB = BA
        product_shape = torch.Size((*A.shape[:-2], A.shape[-2], B.shape[-1]))
        super().__init__(
            product_shape, hermitian=hermitian, dtype=get_dtype(A, B), device=A.device
        )
        self.args = (A, B)

    def _matvec(self, x):
        return self.args[0].matvec(self.args[1].matvec(x))

    def _rmatvec(self, x):
        return self.args[1].rmatvec(self.args[0].rmatvec(x))

    def _rmatmat(self, x):
        return self.args[1].rmatmat(self.args[0].rmatmat(x))

    def _matmat(self, x):
        return self.args[0].matmat(self.args[1].matmat(x))

    def _adjoint(self):
        A, B = self.args
        return B.H @ A.H

    def __repr__(self):
        return f"{self.args[0]!r} @ {self.args[1]!r}"


class _ScaledMVPOperator(MVPOperator):
    def __init__(self, A: MVPOperator, alpha):
        if not isinstance(A, MVPOperator):
            raise ValueError("MVPOperator expected as A")
        if not util.isscalar(alpha):
            raise ValueError("scalar expected as alpha")
        if isinstance(A, _ScaledMVPOperator):
            A, alpha_original, _ = A.args
            # Avoid in-place multiplication so that we don't accidentally mutate
            # the original prefactor.
            alpha = alpha * alpha_original

        super().__init__(A.shape, hermitian=A.hermitian, dtype=A.dtype, device=A.device)
        alpha_conj = torch.conj(alpha) if torch.is_tensor(alpha) else np.conj(alpha)
        self.args = (A, alpha, alpha_conj)
        # Note: args[1] is alpha (a scalar), so use `*` below, not `@`

    def _matvec(self, x):
        return self.args[1] * self.args[0].matvec(x)

    def _rmatvec(self, x):
        return self.args[2] * self.args[0].rmatvec(x)

    def _rmatmat(self, x):
        return self.args[2] * self.args[0].rmatmat(x)

    def _matmat(self, x):
        return self.args[1] * self.args[0].matmat(x)

    def _adjoint(self):
        A, alpha, alpha_conj = self.args
        return A.H * alpha_conj

    def __repr__(self):
        A, alpha, alpha_conj = self.args
        return f"{alpha!r} * {A!r}"


class _PowerMVPOperator(MVPOperator):
    def __init__(self, A: MVPOperator, p: int):
        if not isinstance(A, MVPOperator):
            raise ValueError("MVPOperator expected as A")
        if A.shape[-2] != A.shape[-1]:
            raise ValueError(
                f"square MVPOperator expected, got {A!r}, with shape {A.shape}"
            )
        if not util.isintlike(p) or p < 0:
            raise ValueError("non-negative integer expected as p")

        super().__init__(A.shape, hermitian=A.hermitian, dtype=A.dtype, device=A.device)
        self.args = (A, p)

    def _power(self, fun, x):
        res = x
        for _ in range(self.args[1]):
            res = fun(res)
        return res

    def _matvec(self, x):
        return self._power(self.args[0].matvec, x)

    def _rmatvec(self, x):
        return self._power(self.args[0].rmatvec, x)

    def _rmatmat(self, x):
        return self._power(self.args[0].rmatmat, x)

    def _matmat(self, x):
        return self._power(self.args[0].matmat, x)

    def _adjoint(self):
        A, p = self.args
        return A.H**p

    def __repr__(self):
        A, p = self.args
        return f"{A!r} ^ {p!r}"


class MatrixMVPOperator(MVPOperator):
    def __init__(self, A: Float[Tensor, ("... M N")], hermitian: bool = False):
        assert len(A.shape) >= 2
        super().__init__(A.shape, hermitian=hermitian, dtype=A.dtype, device=A.device)
        self.A = A
        self.__adj = None
        self.args = (A,)

    def _matmat(self, X):
        return self.A @ X

    def _adjoint(self):
        if self.__adj is None:
            self.__adj = MatrixMVPOperator(self.A.mH)
        return self.__adj

    def __repr__(self):
        hermitian = f", hermitian" if self.hermitian else ""
        dtype = f", dtype={self.dtype!r}" if self.dtype is not None else ""
        return f"MatrixMVPOperator({self.A.shape!r}{hermitian}{dtype})"


class IdentityMVPOperator(MVPOperator):
    def __init__(self, N, B: tuple[int, ...] = None, dtype=None, device=None):
        shape = (N, N) if B is None else (*B, N, N)
        super().__init__(torch.Size(shape), hermitian=True, dtype=dtype, device=device)

    def _matvec(self, x):
        return x

    def _rmatvec(self, x):
        return x

    def _rmatmat(self, x):
        return x

    def _matmat(self, x):
        return x

    def _adjoint(self):
        return self

    def __repr__(self):
        N = self.shape[0]
        return f"I_{N}"


class ScipyMVPOperator(sclin.LinearOperator):
    def __init__(self, mvp_operator: MVPOperator, dtype=None):
        shape = mvp_operator.shape
        assert (
            len(shape) == 2
        ), "ScipyMVPOperator supports only non-batched operators for now"
        if dtype is None:
            dtype = torch.empty((1,), dtype=mvp_operator.dtype).numpy().dtype
        super().__init__(dtype, shape)

        self.operator = mvp_operator
        self.device = self.operator.device

    def _matvec(self, X):
        X_torch = torch.from_numpy(X).to(self.device, self.operator.dtype)
        out_unsqueeze = False
        if len(X_torch.shape) == 2 and X_torch.shape[-1] == 1:
            X_torch = X_torch.squeeze(-1)
            out_unsqueeze = True
        out = self.operator._matvec(X_torch)
        if out_unsqueeze:
            out = out.unsqueeze(-1)
        return out.detach().cpu().numpy().astype(self.dtype)

    def _matmat(self, X):
        X_torch = torch.from_numpy(X).to(self.device, self.operator.dtype)
        out = self.operator._matmat(X_torch)
        return out.detach().cpu().numpy().astype(self.dtype)

    def _adjoint(self):
        if self.operator.hermitian:
            return self
        return ScipyMVPOperator(self.operator._adjoint())

class ListSumMVPOperator(MVPOperator):
    def __init__(self, all_ops: List[MVPOperator]):
        assert len(all_ops) >= 1
        shape = all_ops[0].shape
        device = all_ops[0].device
        dtype = all_ops[0].dtype # temp
        hermitian = True
        for op in all_ops:
            assert isinstance(op, MVPOperator)
            assert op.shape == shape
            assert op.device == device
            assert op.dtype == dtype
            hermitian = hermitian and op.hermitian
        self.args = all_ops
        super().__init__(
            shape, hermitian=hermitian, dtype=dtype, device=device
        )

    def _apply(self, fn, x):
        res = None
        for op in self.args:
            op_x = fn(op, x)
            if res is None:
                res = op_x
            else:
                res = res + op_x
        return res

    def _matvec(self, x):
        return self._apply(lambda op, x: op.matvec(x), x)

    def _rmatvec(self, x):
        return self._apply(lambda op, x: op.rmatvec(x), x)

    def _rmatmat(self, x):
        return self._apply(lambda op, x: op.rmatmat(x), x)
    
    def _matmat(self, x):
        return self._apply(lambda op, x: op.matmat(x), x)

    def _adjoint(self):
        return ListSumMVPOperator([op.H for op in self.args])

    def __repr__(self):
        return f"ListSum({len(self.args)})"

class ListProdMVPOperator(MVPOperator):
    def __init__(self, all_ops: List[MVPOperator]):
        assert len(all_ops) >= 1
        shape = all_ops[0].shape
        device = all_ops[0].device
        dtype = all_ops[0].dtype # temp
        hermitian = False
        for op in all_ops:
            assert isinstance(op, MVPOperator)
            assert op.shape == shape
            assert op.device == device
            assert op.dtype == dtype
            # hermitian = hermitian and op.hermitian
        self.args = all_ops[::-1]
        super().__init__(
            shape, hermitian=hermitian, dtype=dtype, device=device
        )

    def _apply(self, fn, x):
        res = x
        for op in self.args:
            x = fn(op, x)
        return res

    def _matvec(self, x):
        return self._apply(lambda op, x: op.matvec(x), x)

    def _rmatvec(self, x):
        return self._apply(lambda op, x: op.rmatvec(x), x)

    def _rmatmat(self, x):
        return self._apply(lambda op, x: op.rmatmat(x), x)
    
    def _matmat(self, x):
        return self._apply(lambda op, x: op.matmat(x), x)

    def _adjoint(self):
        return ListProdMVPOperator(self.args)

    def __repr__(self):
        return f"ListProd({len(self.args)})"
