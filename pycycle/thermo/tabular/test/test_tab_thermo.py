import unittest

import numpy as np 

import openmdao.api as om
from openmdao.utils.assert_utils import assert_near_equal

from pycycle.constants import AIR_JETA_TAB_SPEC, TAB_AIR_FUEL_COMPOSITION
from pycycle.thermo.tabular.tabular_thermo import SetTotalTP

OUTPUTS = ('h', 'S', 'gamma', 'Cp', 'Cv', 'rho', 'R')


def _run(interp_method, composition, P, T):
    p = om.Problem()
    p.model = SetTotalTP(spec=AIR_JETA_TAB_SPEC, composition=TAB_AIR_FUEL_COMPOSITION,
                         interp_method=interp_method)
    p.setup()
    p['composition'] = composition
    p['P'] = P
    p['T'] = T
    p.run_model()
    return p


class TabThermoUnitTest(unittest.TestCase): 

    def test_tab_thermo(self): 

        p = _run('slinear', 0.04, 101325*3, 1000)

        TOL = 5e-4 
        assert_near_equal(p.get_val('h'), -940746.85004758, tolerance=TOL)
        assert_near_equal(p.get_val('S'),  7967.73852287, tolerance=TOL)
        assert_near_equal(p.get_val('gamma'),  1.3094714, tolerance=TOL)
        assert_near_equal(p.get_val('Cp'),  1214.3836316, tolerance=TOL)
        assert_near_equal(p.get_val('Cv'),  927.3899091, tolerance=TOL)
        assert_near_equal(p.get_val('rho'),  1.05951464, tolerance=TOL)
        assert_near_equal(p.get_val('R'),  286.9948147750743, tolerance=TOL)

    def test_bspline_reproduces_table_at_grid_nodes(self):
        # an interpolating spline passes through the tabulated data
        spec = AIR_JETA_TAB_SPEC
        (far_key,) = TAB_AIR_FUEL_COMPOSITION
        i, j, k = len(spec[far_key]) // 2, len(spec['P']) // 2, len(spec['T']) // 2
        p = _run('bspline', spec[far_key][i], spec['P'][j], spec['T'][k])
        for out in OUTPUTS:
            assert_near_equal(p.get_val(out), spec[out][i, j, k], tolerance=1e-10)

    def test_bspline_close_to_slinear_between_nodes(self):
        lin = _run('slinear', 0.04, 101325*3, 1000)
        spl = _run('bspline', 0.04, 101325*3, 1000)
        for out in OUTPUTS:
            assert_near_equal(spl.get_val(out), lin.get_val(out), tolerance=1e-3)

    def test_bspline_partials(self):
        p = om.Problem()
        p.model = SetTotalTP(spec=AIR_JETA_TAB_SPEC, composition=TAB_AIR_FUEL_COMPOSITION,
                             interp_method='bspline')
        p.setup(force_alloc_complex=True)
        p['composition'] = 0.04
        p['P'] = 101325*3
        p['T'] = 1000
        p.run_model()
        data = p.check_partials(method='cs', out_stream=None, includes=['tab'])
        for (of, wrt), d in data['tab'].items():
            assert_near_equal(d['J_fwd'], d['J_fd'], tolerance=1e-6)


if __name__ == "__main__": 

    unittest.main()
