"""Tensor-product cubic B-spline lookup of the tabular thermo data (C2, coefficients built once).

Same inputs/outputs as the MetaModelStructuredComp in SetTotalTP. OpenMDAO's 'akima' is C1 but
rebuilds its slopes on every call in Python, which made the L2 engine solves 10-15x slower than
'slinear'. Here the spline coefficients for each output are solved once per process (scipy
NdBSpline) and evaluated in compiled code, with analytic partials.
"""
import numpy as np
import openmdao.api as om
from scipy.interpolate import NdBSpline, make_interp_spline

_CACHE = {}


def _splines(spec, params, outputs):
    key = (id(spec), tuple(params), tuple(outputs))
    if key not in _CACHE:
        grids = [np.asarray(spec[p], dtype=float) for p in params]
        spl = {}
        for out in outputs:
            c = np.asarray(spec[out], dtype=float)
            knots = []
            for ax, x in enumerate(grids):
                # BSpline stores the interpolation axis first; keep the table's axis order
                s1 = make_interp_spline(x, np.moveaxis(c, ax, 0), k=3, axis=0)
                knots.append(s1.t)
                c = np.moveaxis(s1.c, 0, ax)
            spl[out] = NdBSpline(tuple(knots), c, 3, extrapolate=True)
        _CACHE[key] = spl
    return _CACHE[key]


class BSplineThermoTable(om.ExplicitComponent):
    def initialize(self):
        self.options.declare('spec', recordable=False)
        self.options.declare('params', types=list, desc='table axes in spec order, e.g. [FAR, P, T]')
        self.options.declare('defaults', types=dict)
        self.options.declare('units', types=dict)
        self.options.declare('outputs', types=dict, desc='{name: (default, units)}')

    def setup(self):
        units, defaults = self.options['units'], self.options['defaults']
        for p in self.options['params']:
            self.add_input(p, defaults[p], units=units.get(p))
        for name, (val, u) in self.options['outputs'].items():
            self.add_output(name, val, units=u)
            self.declare_partials(name, self.options['params'])
        self._spl = _splines(self.options['spec'], self.options['params'], list(self.options['outputs']))
        n = len(self.options['params'])
        self._nus = [tuple(int(i == j) for j in range(n)) for i in range(n)]

    def _x(self, inputs):
        return np.array([[float(np.real(inputs[p][0])) for p in self.options['params']]])

    def compute(self, inputs, outputs):
        x = self._x(inputs)
        cs = self.under_complex_step
        for name, spl in self._spl.items():
            val = spl(x)[0]
            if cs:  # first-order complex step: f(x + ih) = f(x) + i h f'(x)
                im = sum(spl(x, nu=nu)[0] * np.imag(inputs[p][0])
                         for p, nu in zip(self.options['params'], self._nus))
                val = val + 1j * im
            outputs[name] = val

    def compute_partials(self, inputs, partials):
        x = self._x(inputs)
        for name, spl in self._spl.items():
            for p, nu in zip(self.options['params'], self._nus):
                partials[name, p] = spl(x, nu=nu)[0]
