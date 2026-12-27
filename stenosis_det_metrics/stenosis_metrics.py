"""
Metrics of the TopBrain 2026 stenosis detection track.

Each case is scored per vessel of interest (VOI): CTA cases on all 24 VOIs,
MRA cases on the 17 arterial VOIs. The 7 venous VOIs do not apply to MRA, so
whatever a prediction says about them on an MRA case is ignored.

A stenosis JSON gives each scored vessel one grade on an ordinal scale:

    none (0) < moderate (1) < severe (2) < occlusion (3) < missing (4)

* a vessel that is not mentioned is "none";
* a vessel with several entries in "stenoses" gets the worst of their grades;
* a vessel listed in "missing" is "missing", whatever "stenoses" says about it.

For each VOI, the (ground truth, prediction) grade pairs of all cases are
counted in a confusion matrix. Two metrics are computed from these matrices.

Balanced accuracy (0 to 1, higher is better):

1. For each VOI, compute the recall of each ground-truth grade: of the cases in
   which the VOI has this ground-truth grade, the fraction in which exactly
   this grade was predicted.
2. For each VOI, average the recalls of its grades.
3. Average the results of step 2 over all VOIs.

Balanced mean absolute grade error (0 to 4, lower is better):

1. For each VOI, compute the mean absolute grade error of each ground-truth
   grade: over the cases in which the VOI has this ground-truth grade, the
   average of |predicted grade - ground-truth grade|.
2. For each VOI, average these errors over its grades.
3. Average the results of step 2 over all VOIs.

So every VOI counts the same, however many cases it has.

A grade that never occurs in a VOI's ground truth has neither a recall nor an
error, so it is left out of step 2 for that VOI (as in scikit-learn's
balanced_accuracy_score). A VOI without any case, such as the venous VOIs when
all cases are MRA, is left out of step 3. Locations and diameters are not
scored.

Means are computed with exact fractions and rounded to float once, so the
values do not depend on the Python version.

To check that stenosis JSON files follow the format:

    python stenosis_metrics.py FILE [FILE ...]
"""

import argparse
import json
import sys
from fractions import Fraction

GRADES = ("none", "moderate", "severe", "occlusion", "missing")
GRADE_VALUES = {grade: value for value, grade in enumerate(GRADES)}
NONE = GRADE_VALUES["none"]
MISSING = GRADE_VALUES["missing"]

# The grades an entry of "stenoses" can have
STENOSIS_GRADES = ("moderate", "severe", "occlusion")

# The 24 vessels of interest, in the order of the TopBrain TB56 label map
ARTERIAL_VESSELS = (
    "BA",
    "R-P1P2",
    "L-P1P2",
    "R-ICA-C6-C7",
    "R-M1",
    "L-ICA-C6-C7",
    "L-M1",
    "R-A1A2",
    "L-A1A2",
    "R-M2",
    "L-M2",
    "R-VA",
    "L-VA",
    "R-OA",
    "L-OA",
    "R-ICA-C1-C5",
    "L-ICA-C1-C5",
)
VENOUS_VESSELS = ("VoG", "StS", "SSS", "R-TS", "L-TS", "R-SigS", "L-SigS")
VESSELS = ARTERIAL_VESSELS + VENOUS_VESSELS

CTA = "CTA"
MRA = "MRA"
# The vessels scored for each modality: venous VOIs do not apply to MRA
SCORED_VESSELS = {CTA: VESSELS, MRA: ARTERIAL_VESSELS}


class StenosisFormatError(ValueError):
    """A stenosis JSON document does not follow the challenge format."""


def parse_stenosis_json(data, *, source="stenosis JSON"):
    """Check a stenosis JSON document and return (stenoses, missing).

    `stenoses` is a list of (vessel, grade) pairs and `missing` a list of
    vessels. A document without "stenoses" or "missing" counts as having an
    empty list. Only what is scored is checked: "location", "d_normal",
    "d_stenosis" and any other key of a stenosis entry are ignored.

    Raises StenosisFormatError, naming `source` and the offending value.
    """
    if not isinstance(data, dict):
        raise StenosisFormatError(
            f"{source}: expected a JSON object with 'stenoses' and 'missing' lists, "
            f"got {type(data).__name__} {_brief(data)}"
        )
    unexpected_keys = sorted(set(data) - {"stenoses", "missing"})
    if unexpected_keys:
        raise StenosisFormatError(
            f"{source}: unexpected key(s) {unexpected_keys}; "
            "only 'stenoses' and 'missing' are allowed"
        )

    stenosis_entries = data.get("stenoses", [])
    missing_vessels = data.get("missing", [])
    for key, value in (("stenoses", stenosis_entries), ("missing", missing_vessels)):
        if not isinstance(value, list):
            raise StenosisFormatError(
                f"{source}: '{key}' must be a list, got {type(value).__name__} "
                f"{_brief(value)}"
            )

    stenoses = []
    for index, entry in enumerate(stenosis_entries):
        where = f"{source}: stenoses[{index}]"
        if not isinstance(entry, dict):
            raise StenosisFormatError(f"{where} must be an object, got {_brief(entry)}")
        for key in ("vessel", "grade"):
            if key not in entry:
                raise StenosisFormatError(f"{where} has no '{key}': {_brief(entry)}")
        _check_vessel(entry["vessel"], where=where)
        grade = entry["grade"]
        if not (isinstance(grade, str) and grade in STENOSIS_GRADES):
            raise StenosisFormatError(
                f"{where}: unknown grade {_brief(grade)}; "
                f"expected one of {list(STENOSIS_GRADES)}"
            )
        stenoses.append((entry["vessel"], grade))

    for index, vessel in enumerate(missing_vessels):
        _check_vessel(vessel, where=f"{source}: missing[{index}]")

    return stenoses, list(missing_vessels)


def _check_vessel(vessel, *, where):
    if not (isinstance(vessel, str) and vessel in VESSELS):
        raise StenosisFormatError(
            f"{where}: unknown vessel {_brief(vessel)}; expected one of {list(VESSELS)}"
        )


def _brief(value, limit=80):
    """repr() of a value for an error message, cut to `limit` characters."""
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def vessel_grades(stenosis_json, scored_vessels, *, source="stenosis JSON"):
    """Give each scored vessel one grade, from the content of a stenosis JSON file.

    A vessel that is not mentioned is "none". A vessel with several entries in
    "stenoses" gets the worst of their grades. A vessel listed in "missing" is
    "missing", whatever "stenoses" says about it.

    Parameters
    ----------
    stenosis_json : dict
        Content of a prediction or ground-truth file, as loaded by json.load():
        {"stenoses": [{"vessel": "BA", "grade": "severe"}], "missing": ["L-OA"]}

    scored_vessels : tuple of str
        Names of the vessels to grade: SCORED_VESSELS[CTA] or
        SCORED_VESSELS[MRA]. Entries about any other vessel, such as a venous
        VOI on MRA, are ignored.

    source : str
        How error messages name the file, such as
        "ground truth topcow_ct_001.json"

    Returns
    -------
    dict of str to int
        The grade value of every scored vessel, from 0 (none) to 4 (missing).
        For the example above: 2 for "BA", 4 for "L-OA" and 0 for all others.

    Raises
    ------
    StenosisFormatError
        If the content does not follow the challenge format
    """
    stenoses, missing = parse_stenosis_json(stenosis_json, source=source)
    grades = dict.fromkeys(scored_vessels, NONE)
    for vessel, grade in stenoses:
        if vessel in grades:
            grades[vessel] = max(grades[vessel], GRADE_VALUES[grade])
    for vessel in missing:
        if vessel in grades:
            grades[vessel] = MISSING
    return grades


def evaluate_case(
    prediction_json,
    ground_truth_json,
    *,
    case_id,
    modality,
    gt_filename,
    prediction_source=None,
):
    """Compare the predicted grade of each vessel with the ground truth, for one case.

    Parameters
    ----------
    prediction_json : dict
        Content of the algorithm's head-vessel-stenosis-detection.json for this
        case, as loaded by json.load()

    ground_truth_json : dict
        Content of the case's ground-truth file, in the same format

    case_id : str
        Name of the case in metrics.json, such as "topcow_ct_001"

    modality : str
        CTA or MRA. It decides which vessels are scored: all 24 VOIs on CTA,
        the 17 arterial VOIs on MRA.

    gt_filename : str
        Name of the ground-truth file, for metrics.json and error messages

    prediction_source : str, optional
        How error messages name the prediction. If not given, they say
        "prediction for case <case_id>".

    Returns
    -------
    dict
        The entry of this case in the "results" list of metrics.json:

        * case_id, gt_filename, modality: as passed in
        * n_vessels: number of scored vessels, 24 on CTA and 17 on MRA
        * n_correct: number of vessels whose predicted grade is exactly the
          ground-truth grade
        * grades: both grades of every scored vessel, by name, such as
          {"BA": {"gt": "severe", "pred": "moderate"}, ...}

        A case has no score of its own: aggregate() computes the metrics from
        the grades of all cases.

    Raises
    ------
    StenosisFormatError
        If the prediction or the ground truth does not follow the challenge
        format

    ValueError
        If the modality is neither CTA nor MRA
    """
    if modality not in SCORED_VESSELS:
        raise ValueError(
            f"case {case_id}: unknown modality {modality!r}; "
            f"expected one of {list(SCORED_VESSELS)}"
        )
    vessels = SCORED_VESSELS[modality]
    gt = vessel_grades(
        ground_truth_json, vessels, source=f"ground truth {gt_filename}"
    )
    pred = vessel_grades(
        prediction_json,
        vessels,
        source=prediction_source or f"prediction for case {case_id}",
    )
    n_correct = sum(gt[vessel] == pred[vessel] for vessel in vessels)
    return {
        "case_id": case_id,
        "gt_filename": gt_filename,
        "modality": modality,
        "n_vessels": len(vessels),
        "n_correct": n_correct,
        "grades": {
            vessel: {"gt": GRADES[gt[vessel]], "pred": GRADES[pred[vessel]]}
            for vessel in vessels
        },
    }


def confusion_matrix(gt_grade_values, pred_grade_values):
    """Count how often each ground-truth grade was predicted as each grade.

    Parameters
    ----------
    gt_grade_values : list of int
        Ground-truth grade values, from 0 (none) to 4 (missing). For the matrix
        of one vessel, these are the vessel's grades in all cases.

    pred_grade_values : list of int
        Predicted grade values, in the same order as gt_grade_values

    Returns
    -------
    list of 5 lists of 5 int
        One row per ground-truth grade and one column per predicted grade, both
        in the order none, moderate, severe, occlusion, missing: matrix[2][1]
        is how often "severe" (2) was predicted as "moderate" (1). Correct
        predictions are on the diagonal.

        For example, confusion_matrix([0, 0, 0, 2], [0, 0, 3, 1]) returns

            [[2, 0, 0, 1, 0],    "none" predicted twice as "none", once as "occlusion"
             [0, 0, 0, 0, 0],
             [0, 1, 0, 0, 0],    "severe" predicted once as "moderate"
             [0, 0, 0, 0, 0],
             [0, 0, 0, 0, 0]]

    Raises
    ------
    ValueError
        If the two lists differ in length, or a value is not from 0 to 4
    """
    matrix = [[0] * len(GRADES) for _ in GRADES]
    for gt, pred in zip(gt_grade_values, pred_grade_values, strict=True):
        if not (0 <= gt < len(GRADES) and 0 <= pred < len(GRADES)):
            raise ValueError(f"grade values must be 0 to 4, got {gt} and {pred}")
        matrix[gt][pred] += 1
    return matrix


def balanced_scores(matrix):
    """(balanced accuracy, balanced MAE) of a confusion matrix, as Fractions.

    Both are means over the grades that occur in the ground truth. Both are
    None if the matrix is empty.
    """
    recalls, errors = [], []
    for gt, row in enumerate(matrix):
        support = sum(row)
        if support == 0:
            continue
        total_error = sum(count * abs(pred - gt) for pred, count in enumerate(row))
        recalls.append(Fraction(row[gt], support))
        errors.append(Fraction(total_error, support))
    return _mean(recalls), _mean(errors)


def aggregate(results):
    """Compute the leaderboard metrics from the case results.

    Each vessel is scored on its own confusion matrix over all cases, and the
    scores are averaged over the vessels.
    """
    per_vessel = {}
    accuracies, errors = [], []
    for vessel in VESSELS:
        pairs = [r["grades"][vessel] for r in results if vessel in r["grades"]]
        matrix = _count_pairs(pairs)
        accuracy, mae = balanced_scores(matrix)
        accuracies.append(accuracy)
        errors.append(mae)
        per_vessel[vessel] = {
            "n_cases": len(pairs),
            "n_grades_used": sum(any(row) for row in matrix),
            "balanced_accuracy": _to_float(accuracy),
            "balanced_mae": _to_float(mae),
            "rows_gt_cols_pred": matrix,
        }

    all_pairs = [pair for r in results for pair in r["grades"].values()]
    return {
        "balanced_accuracy": _to_float(_mean(accuracies)),
        "balanced_mae": _to_float(_mean(errors)),
        "n_vessels_used": sum(scores["n_cases"] > 0 for scores in per_vessel.values()),
        "n_cases": len(results),
        "n_cases_cta": sum(result["modality"] == CTA for result in results),
        "n_cases_mra": sum(result["modality"] == MRA for result in results),
        "n_case_vessel_pairs": len(all_pairs),
        "per_vessel": per_vessel,
        # All vessels together, as an overview: no score is computed from it
        "confusion_matrix": {
            "labels": list(GRADES),
            "rows_gt_cols_pred": _count_pairs(all_pairs),
        },
    }


def _count_pairs(pairs):
    """Confusion matrix of the {"gt": grade, "pred": grade} pairs of case results."""
    return confusion_matrix(
        [GRADE_VALUES[pair["gt"]] for pair in pairs],
        [GRADE_VALUES[pair["pred"]] for pair in pairs],
    )


def _mean(values):
    """Mean of the values that are not None, or None if there are none."""
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values, Fraction(0)) / len(values)


def _to_float(value):
    return None if value is None else float(value)


def check_files(argv=None):
    """Check stenosis JSON files; exits 1 if any of them is invalid."""
    parser = argparse.ArgumentParser(
        description="Check that stenosis JSON files follow the challenge format."
    )
    parser.add_argument("files", nargs="+", help="stenosis JSON files")
    args = parser.parse_args(argv)

    n_invalid = 0
    for path in args.files:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            parse_stenosis_json(data, source=path)
        except StenosisFormatError as error:
            message = str(error)
        except (OSError, ValueError) as error:  # unreadable, not UTF-8, or not JSON
            message = f"{path}: {error}"
        else:
            continue
        print(f"INVALID {message}", file=sys.stderr)
        n_invalid += 1
    print(f"{len(args.files) - n_invalid} of {len(args.files)} file(s) valid")
    return 1 if n_invalid else 0


if __name__ == "__main__":
    raise SystemExit(check_files())
