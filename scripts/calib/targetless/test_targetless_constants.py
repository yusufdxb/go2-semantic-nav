"""Pin every registered constant (docs/preregistration/targetless-calibration.md) and the tool constants.

A failing test here means a threshold drifted. The pre-registration says bars do not change after the
first session; a deviation is written into the results, never into these numbers.
"""

import math

import common as cm
import evaluate_heldout as eh
import latency_from_capture as lfc
import latency_split as ls


def test_registered_constants():
    assert cm.RNG_SEED == 20261207
    assert cm.H1_RESAMPLES == 2000
    assert cm.H1_PASS_FRACTION == 0.95
    assert cm.H1_PERTURB_DEG == 1.0 and cm.H1_PERTURB_M == 0.03 and cm.H1_N_PERTURBATIONS == 12
    assert cm.H2_MAX_MEDIAN_PX == 3.0 and cm.H2_MAX_RATIO_TO_NOMINAL == 0.5
    assert cm.TRUNCATION_PX == 20.0
    assert cm.H3_MAX_ROT_DEG == 0.3 and cm.H3_MAX_TRANS_M == 0.02
    assert cm.H3_DISTINCT_ROT_DEG == 1.0 and cm.H3_DISTINCT_TRANS_M == 0.03 and cm.H3_AMBIGUITY_FRACTION == 0.05
    assert cm.H3_N_STARTS == 6 and cm.H3_N_BOOTSTRAP_FITS == 5
    assert cm.OBS_CONTRAST_DEG == 1.0 and cm.OBS_CONTRAST_M == 0.02 and cm.OBS_MIN_SE == 3.0
    assert cm.MIN_HELDOUT_VIEWPOINTS == 3
    assert cm.L2_MAX_LAG_DIFF_S == 0.010 and cm.N_LATENCY_TURNS == 8
    assert cm.ABSOLUTE_ACCURACY == "not measurable without external ground truth"
    # L1 reuses latency_from_capture's gates unchanged
    assert lfc.MIN_RATE_RMS == 0.2 and lfc.MIN_CORR == 0.6
    assert ls.MAX_LAG_S == 0.5 and ls.STEP_S == 0.005


def test_perturbations_are_the_registered_twelve():
    qs = [cm.unit_perturbation(a, s) for a in range(6) for s in (1, -1)]
    assert len(qs) == 12
    mags = sorted({round(float(abs(q).max()), 9) for q in qs})
    assert mags == sorted([0.03, round(math.radians(1.0), 9)])


def test_tool_constants():
    assert (cm.CANNY_LO, cm.CANNY_HI, cm.EDGE_BLUR_PX, cm.MEDIAN_FRAMES) == (40, 120, 5, 15)
    assert (cm.VOXEL_M, cm.DISC_JUMP_M, cm.DISC_SEARCH_PX, cm.MIN_DISC_POINTS) == (0.01, 0.3, 20, 50)
    assert (cm.STILL_MAX_M, cm.STILL_MAX_DEG) == (0.03, 1.0)
    assert (cm.PERTURBED_START_DEG, cm.PERTURBED_START_M, cm.CONTRAST_SE_RESAMPLES) == (2.0, 0.03, 2000)
    assert eh.cm is cm
