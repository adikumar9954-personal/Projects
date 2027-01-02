"""
models/role_overlap_test.py
===========================
The clean test of role overlap on 2014-15 to 2019-20, six seasons nothing in this project had
looked at. These rules, and the predictions in reports/role_overlap_predictions.json, were
committed before any result of those seasons was computed.

Why it is needed: 2020-21 to 2025-26 were explored many times. The idea that shot creators
overlap came from those seasons, so they cannot also prove it.

Rules
  1. The pattern as a whole passes if the share of the predicted effect that shows up has a
     95% range above zero. 1 means it shows up in full, 0 means not at all.
  2. A role's overlap is confirmed if it stood out in 2020-26 (Holm's correction over the four
     roles, 5%) and has the same sign in 2014-20 at the one-sided 5% level.
  3. A reason (one part of the points, for a role that stood out) is confirmed in the same way:
     Holm's correction over those parts in 2020-26, same sign at one-sided 5% in 2014-20.
  4. Everything else makes no prediction. Its 2014-20 estimate is reported, not judged.
The test runs once and nothing is adjusted afterwards.
"""

import numpy as np
from scipy.stats import norm, t as student_t

from data.build_possessions import PARTS
from models.role_overlap import GAME_GROUPS, joint_test, survives_holm

ONE_SIDED_LEVEL = .05


def predictions_from(roles, effects, covariance, part_effects, part_errors, beyond_effects, beyond_covariance) -> dict:
    """What 2020-26 says will happen in 2014-20. `part_effects`: {part: one number per role}."""
    errors = np.sqrt(np.diag(covariance))
    stands_out = survives_holm(2 * norm.sf(np.abs(effects / errors)))
    reasons = [(role, part) for role in np.flatnonzero(stands_out) for part in PARTS]
    p_values = [2 * student_t.sf(abs(part_effects[part][role] / part_errors[part][role]), GAME_GROUPS - 1) for role, part in reasons]
    clear = survives_holm(p_values)
    beyond_p = joint_test(beyond_effects, beyond_covariance)
    return {"roles": list(roles), "effects": np.asarray(effects).tolist(), "standard_errors": errors.tolist(),
            "stands_out": stands_out.tolist(),
            "parts": {part: {"effects": list(map(float, part_effects[part])), "standard_errors": list(map(float, part_errors[part]))}
                      for part in PARTS},
            "clear_reasons": [{"role": roles[role], "part": part} for (role, part), stands in zip(reasons, clear) if stands],
            "beyond_overlap": {"effects": np.asarray(beyond_effects).tolist(), "p_value": beyond_p, "stands_out": beyond_p < .05}}


def judge(predictions, share, share_error, effects, errors, part_effects, part_errors, beyond_share=None) -> dict:
    """Applies the rules above to the 2014-20 results."""
    roles = predictions["roles"]

    def confirmed(predicted, found, error, tail):
        return bool(tail(np.sign(predicted) * found / error) < ONE_SIDED_LEVEL)

    verdict = {"whole_pattern": {"share_seen": share, "standard_error": share_error,
                                 "range": [share - 1.96 * share_error, share + 1.96 * share_error],
                                 "passes": bool(share - 1.96 * share_error > 0)}}
    verdict["roles"] = [{"role": role, "predicted": predictions["effects"][i], "found": float(effects[i]), "standard_error": float(errors[i]),
                         "predicted_to_matter": predictions["stands_out"][i],
                         "confirmed": confirmed(predictions["effects"][i], effects[i], errors[i], norm.sf) if predictions["stands_out"][i] else None}
                        for i, role in enumerate(roles)]
    verdict["reasons"] = []
    for reason in predictions["clear_reasons"]:
        i, part = roles.index(reason["role"]), reason["part"]
        predicted = predictions["parts"][part]["effects"][i]
        found, error = float(part_effects[part][i]), float(part_errors[part][i])
        verdict["reasons"].append({**reason, "predicted": predicted, "found": found, "standard_error": error,
                                   "confirmed": confirmed(predicted, found, error, lambda z: student_t.sf(z, GAME_GROUPS - 1))})
    if predictions["beyond_overlap"]["stands_out"] and beyond_share is not None:
        slope, error = beyond_share
        verdict["beyond_overlap"] = {"share_seen": slope, "standard_error": error, "confirmed": bool(norm.sf(slope / error) < ONE_SIDED_LEVEL)}
    return verdict
