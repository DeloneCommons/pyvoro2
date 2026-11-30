"""Complete exact Cartesian-box enumeration in the represented native lattice.

This is the private G1a search primitive, not a nearest-image solver. Exhausting
an allowance raises explicitly, including after any already yielded candidates.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor


class SearchIncomplete(Exception):
    """The occurrence's phase allowance ended before all alternatives."""


@dataclass(slots=True)
class WorkAllowance:
    limit: int
    used: int = 0

    def charge(self):
        if self.used >= self.limit:
            raise SearchIncomplete
        self.used += 1


def enumerate_box(lattice, axes, bounds, work):
    """Yield all allowed integer row coefficients inside closed exact bounds.

    Native rows are diagonal or lower triangular with positive diagonal. Each
    integer prefix extension costs one unit, including fixed inactive zeros.
    All arithmetic, bounds and coefficients are arbitrary precision.
    """
    dim = len(axes)
    if any(lo > hi for lo, hi in bounds):
        return
    coefficients = [0] * dim

    def visit(axis):
        if axis < 0:
            yield tuple(coefficients)
            return
        offset = sum(coefficients[k] * lattice[k][axis]
                     for k in range(axis + 1, dim))
        lo, hi = bounds[axis]
        if axes[axis]:
            diagonal = lattice[axis][axis]
            lower = ceil(Fraction(lo - offset) / diagonal)
            upper = floor(Fraction(hi - offset) / diagonal)
            choices = range(lower, upper + 1)
        else:
            choices = (0,) if lo <= offset <= hi else ()
        for value in choices:
            work.charge()
            coefficients[axis] = value
            yield from visit(axis - 1)

    yield from visit(dim - 1)
