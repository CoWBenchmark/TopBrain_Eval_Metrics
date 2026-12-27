"""
Unit tests of stenosis_metrics.py, with hand-computed values.

Run from example_evaluation_method/:
    python -m pytest
"""

import json
import random
import statistics
import warnings
from fractions import Fraction

import pytest
from sklearn import metrics as sklearn_metrics

from stenosis_metrics import (
    ARTERIAL_VESSELS,
    CTA,
    GRADE_VALUES,
    GRADES,
    MRA,
    SCORED_VESSELS,
    VENOUS_VESSELS,
    VESSELS,
    StenosisFormatError,
    aggregate,
    balanced_scores,
    check_files,
    confusion_matrix,
    evaluate_case,
    parse_stenosis_json,
    vessel_grades,
)

NONE, MODERATE, SEVERE, OCCLUSION, MISSING = range(5)

# The example label of topcow_ct_001 in the data release README:
# a L-A1A2 occlusion and six missing vessels
TOPCOW_CT_001 = {
    "stenoses": [{"location": [156, 110, 108], "vessel": "L-A1A2", "grade": "occlusion"}],
    "missing": ["L-ICA-C6-C7", "L-M1", "L-M2", "L-OA", "L-ICA-C1-C5", "R-TS"],
}

NO_FINDINGS = {"stenoses": [], "missing": []}


def stenosis(vessel, grade, **extra):
    return {"location": [100, 100, 50], "vessel": vessel, "grade": grade, **extra}


##################################################################
#### vessels and grades
##################################################################


def test_vessels_of_interest():
    assert len(VESSELS) == len(set(VESSELS)) == 24
    assert set(VESSELS) == {
        "BA",
        *(
            f"{side}-{vessel}"
            for side in "LR"
            for vessel in (
                "ICA-C1-C5",
                "ICA-C6-C7",
                "M1",
                "M2",
                "P1P2",
                "A1A2",
                "VA",
                "OA",
                "TS",
                "SigS",
            )
        ),
        "VoG",
        "StS",
        "SSS",
    }
    assert set(VENOUS_VESSELS) == {"VoG", "StS", "SSS", "L-TS", "R-TS", "L-SigS", "R-SigS"}
    assert len(ARTERIAL_VESSELS) == 17
    assert set(ARTERIAL_VESSELS) == set(VESSELS) - set(VENOUS_VESSELS)


def test_scored_vessels_per_modality():
    """CTA is scored on all 24 vessels, MRA on the 17 arteries"""
    assert SCORED_VESSELS[CTA] == VESSELS
    assert SCORED_VESSELS[MRA] == ARTERIAL_VESSELS


def test_grades_are_ordinal():
    assert GRADE_VALUES == {"none": 0, "moderate": 1, "severe": 2, "occlusion": 3, "missing": 4}
    assert GRADES == ("none", "moderate", "severe", "occlusion", "missing")


##################################################################
#### tests for vessel_grades()
##################################################################


def test_vessel_grades_no_findings():
    """vessels that are not mentioned are 'none'"""
    assert vessel_grades(NO_FINDINGS, VESSELS) == dict.fromkeys(VESSELS, NONE)


def test_vessel_grades_readme_example():
    grades = vessel_grades(TOPCOW_CT_001, VESSELS)

    expected = dict.fromkeys(VESSELS, NONE)
    expected["L-A1A2"] = OCCLUSION
    for vessel in ["L-ICA-C6-C7", "L-M1", "L-M2", "L-OA", "L-ICA-C1-C5", "R-TS"]:
        expected[vessel] = MISSING
    assert grades == expected


@pytest.mark.parametrize(
    "grade_order",
    [
        ["moderate", "occlusion", "severe"],
        ["occlusion", "moderate", "severe"],
        ["severe", "moderate", "occlusion"],
    ],
)
def test_vessel_grades_worst_grade_wins(grade_order):
    """several stenoses on one vessel (as in topcow_ct_008): the worst grade counts"""
    data = {"stenoses": [stenosis("R-P1P2", grade) for grade in grade_order], "missing": []}
    grades = vessel_grades(data, VESSELS)

    assert grades["R-P1P2"] == OCCLUSION
    assert sum(grades.values()) == OCCLUSION


def test_vessel_grades_missing_wins_over_stenoses():
    data = {"stenoses": [stenosis("BA", "severe")], "missing": ["BA"]}

    assert vessel_grades(data, VESSELS)["BA"] == MISSING


def test_vessel_grades_absent_lists_count_as_empty():
    assert vessel_grades({}, VESSELS) == dict.fromkeys(VESSELS, NONE)

    only_stenoses = vessel_grades({"stenoses": [stenosis("L-VA", "severe")]}, VESSELS)
    assert only_stenoses["L-VA"] == SEVERE

    only_missing = vessel_grades({"missing": ["R-OA"]}, VESSELS)
    assert only_missing["R-OA"] == MISSING


def test_vessel_grades_ignore_unscored_fields():
    """location, diameters and any other key of a stenosis entry are not scored"""
    bare = {"stenoses": [{"vessel": "L-M1", "grade": "moderate"}]}
    detailed = {
        "stenoses": [
            stenosis("L-M1", "moderate", d_normal=2.9, d_stenosis=0.7, confidence=0.3)
        ]
    }

    assert vessel_grades(bare, VESSELS) == vessel_grades(detailed, VESSELS)


def test_vessel_grades_ignore_vessels_that_are_not_scored():
    """on MRA, entries about venous vessels are ignored"""
    data = {
        "stenoses": [stenosis("SSS", "occlusion"), stenosis("BA", "moderate")],
        "missing": list(VENOUS_VESSELS),
    }
    grades = vessel_grades(data, ARTERIAL_VESSELS)

    assert list(grades) == list(ARTERIAL_VESSELS)
    assert grades["BA"] == MODERATE
    assert sum(grades.values()) == MODERATE


##################################################################
#### format checks of parse_stenosis_json()
##################################################################


def test_parse_valid_document():
    stenoses, missing = parse_stenosis_json(TOPCOW_CT_001)

    assert stenoses == [("L-A1A2", "occlusion")]
    assert missing == TOPCOW_CT_001["missing"]


@pytest.mark.parametrize(
    "data, message",
    [
        ([], "expected a JSON object with 'stenoses' and 'missing' lists, got list []"),
        ({"stenosis": []}, "unexpected key(s) ['stenosis']"),
        ({"stenoses": {}}, "'stenoses' must be a list, got dict {}"),
        ({"missing": "BA"}, "'missing' must be a list, got str 'BA'"),
        ({"stenoses": ["BA"]}, "stenoses[0] must be an object"),
        ({"stenoses": [{"vessel": "BA"}]}, "stenoses[0] has no 'grade'"),
        ({"stenoses": [{"grade": "severe"}]}, "stenoses[0] has no 'vessel'"),
        ({"stenoses": [stenosis("L-ACA", "severe")]}, "unknown vessel 'L-ACA'"),
        ({"stenoses": [stenosis("ba", "severe")]}, "unknown vessel 'ba'"),
        ({"stenoses": [stenosis("BA", "Severe")]}, "unknown grade 'Severe'"),
        ({"stenoses": [stenosis("BA", "none")]}, "unknown grade 'none'"),
        ({"stenoses": [stenosis("BA", "missing")]}, "unknown grade 'missing'"),
        ({"stenoses": [stenosis("BA", 2)]}, "unknown grade 2"),
        (
            {"stenoses": [stenosis("BA", "severe"), stenosis("BA", "mild")]},
            "stenoses[1]: unknown grade 'mild'",
        ),
        ({"missing": ["BA", "R-ACA"]}, "missing[1]: unknown vessel 'R-ACA'"),
        ({"missing": [["BA"]]}, "missing[0]: unknown vessel ['BA']"),
    ],
)
def test_parse_rejects_invalid_documents(data, message):
    with pytest.raises(StenosisFormatError) as error:
        parse_stenosis_json(data, source="prediction for case x")

    assert message in str(error.value)
    assert str(error.value).startswith("prediction for case x: ")


def test_parse_shortens_long_values():
    with pytest.raises(StenosisFormatError) as error:
        parse_stenosis_json({"missing": "B" * 200})

    assert str(error.value).endswith("got str '" + "B" * 76 + "...")


def test_check_files(tmp_path, capsys):
    """python stenosis_metrics.py FILE...: the format check of do_save.sh"""
    good = tmp_path / "good.json"
    good.write_text(json.dumps(TOPCOW_CT_001))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"stenoses": [stenosis("BA", "Severe")]}))
    broken = tmp_path / "broken.json"
    broken.write_text("{")
    not_utf8 = tmp_path / "not_utf8.json"
    not_utf8.write_bytes(b"\xff")

    assert check_files([str(good)]) == 0
    assert check_files([str(good), str(bad), str(broken), str(not_utf8)]) == 1

    captured = capsys.readouterr()
    assert "1 of 4 file(s) valid" in captured.out
    assert f"INVALID {bad}: stenoses[0]: unknown grade 'Severe'" in captured.err
    assert f"INVALID {broken}: Expecting property name" in captured.err
    assert f"INVALID {not_utf8}: 'utf-8' codec can't decode byte 0xff" in captured.err


##################################################################
#### tests for evaluate_case()
##################################################################


def test_evaluate_case_perfect_prediction():
    result = evaluate_case(
        TOPCOW_CT_001,
        TOPCOW_CT_001,
        case_id="topcow_ct_001",
        modality=CTA,
        gt_filename="topcow_ct_001.json",
    )

    assert result["case_id"] == "topcow_ct_001"
    assert result["gt_filename"] == "topcow_ct_001.json"
    assert result["modality"] == CTA
    assert result["n_vessels"] == 24
    assert result["n_correct"] == 24
    assert list(result["grades"]) == list(VESSELS)
    assert result["grades"]["L-A1A2"] == {"gt": "occlusion", "pred": "occlusion"}
    assert result["grades"]["R-TS"] == {"gt": "missing", "pred": "missing"}
    assert result["grades"]["BA"] == {"gt": "none", "pred": "none"}


def test_evaluate_case_empty_prediction():
    """an empty prediction calls all 24 vessels 'none',
    which is wrong for the occlusion and the 6 missing vessels"""
    result = evaluate_case(
        NO_FINDINGS,
        TOPCOW_CT_001,
        case_id="topcow_ct_001",
        modality=CTA,
        gt_filename="topcow_ct_001.json",
    )

    assert result["n_correct"] == 24 - 7
    assert result["grades"]["L-A1A2"] == {"gt": "occlusion", "pred": "none"}


def test_evaluate_case_mra_ignores_venous_vessels():
    """listing veins as missing on MRA costs nothing; on CTA it is 7 wrong grades"""
    veins_missing = {"stenoses": [], "missing": list(VENOUS_VESSELS)}

    mra = evaluate_case(
        veins_missing, NO_FINDINGS, case_id="mr", modality=MRA, gt_filename="mr.json"
    )
    assert mra["n_vessels"] == 17
    assert mra["n_correct"] == 17
    assert "VoG" not in mra["grades"]

    cta = evaluate_case(
        veins_missing, NO_FINDINGS, case_id="ct", modality=CTA, gt_filename="ct.json"
    )
    assert cta["n_vessels"] == 24
    assert cta["n_correct"] == 17


def test_evaluate_case_names_the_invalid_document():
    bad = {"stenoses": [stenosis("BA", "Severe")], "missing": []}

    with pytest.raises(StenosisFormatError, match="prediction for case case_1: "):
        evaluate_case(
            bad, NO_FINDINGS, case_id="case_1", modality=CTA, gt_filename="case_1.json"
        )

    with pytest.raises(StenosisFormatError, match="ground truth case_1.json: "):
        evaluate_case(
            NO_FINDINGS, bad, case_id="case_1", modality=CTA, gt_filename="case_1.json"
        )

    with pytest.raises(StenosisFormatError, match="my source: "):
        evaluate_case(
            bad,
            NO_FINDINGS,
            case_id="case_1",
            modality=CTA,
            gt_filename="case_1.json",
            prediction_source="my source",
        )


def test_evaluate_case_unknown_modality():
    with pytest.raises(ValueError, match="unknown modality 'PET'"):
        evaluate_case(
            NO_FINDINGS, NO_FINDINGS, case_id="x", modality="PET", gt_filename="x.json"
        )


##################################################################
#### tests for the balanced metrics of one vessel
##################################################################


def test_balanced_scores_hand_example():
    """
    grade   gt  pred                 recall   mean |error|
    none    0   0, 0, 0, 1           3/4      1/4
    moder.  1   1, 2                 1/2      1/2
    severe  2   2                    1        0
    occl.   3   0, 3                 1/2      3/2
    missing 4   4                    1        0
    """
    gt = [0, 0, 0, 0, 1, 1, 2, 3, 3, 4]
    pred = [0, 0, 0, 1, 1, 2, 2, 0, 3, 4]

    matrix = confusion_matrix(gt, pred)
    assert matrix == [
        [3, 1, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [1, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
    ]
    accuracy = (Fraction(3, 4) + Fraction(1, 2) + 1 + Fraction(1, 2) + 1) / 5
    mae = (Fraction(1, 4) + Fraction(1, 2) + 0 + Fraction(3, 2) + 0) / 5
    assert (accuracy, mae) == (Fraction(3, 4), Fraction(9, 20))
    assert balanced_scores(matrix) == (accuracy, mae)


def test_balanced_scores_perfect():
    gt = [0, 0, 0, 1, 2, 3, 4, 4]

    assert balanced_scores(confusion_matrix(gt, gt)) == (1, 0)


def test_balanced_scores_predicting_nothing():
    """if all five grades occur, always predicting 'none' scores 1/5 and an error of
    (0+1+2+3+4)/5, however rare the stenoses are"""
    gt = [0] * 1000 + [1, 2, 3, 4]
    pred = [0] * len(gt)

    assert balanced_scores(confusion_matrix(gt, pred)) == (Fraction(1, 5), 2)


def test_balanced_accuracy_is_not_plain_accuracy():
    """98 healthy cases right and 2 occlusions missed: plain accuracy 0.98,
    but balanced accuracy (1 + 0) / 2"""
    gt = [0] * 98 + [3, 3]
    pred = [0] * 100

    assert balanced_scores(confusion_matrix(gt, pred)) == (Fraction(1, 2), Fraction(3, 2))


def test_grades_without_support_are_left_out():
    """grades that never occur in the ground truth have no recall or error,
    and are left out of both means, even if they are predicted"""
    gt = [0, 0, 1, 1]
    pred = [0, 1, 1, 3]

    accuracy = (Fraction(1, 2) + Fraction(1, 2)) / 2
    mae = (Fraction(1, 2) + Fraction(2, 2)) / 2
    assert balanced_scores(confusion_matrix(gt, pred)) == (accuracy, mae)


def test_balanced_scores_of_an_empty_matrix():
    assert balanced_scores(confusion_matrix([], [])) == (None, None)


def test_confusion_matrix_rejects_invalid_grades():
    with pytest.raises(ValueError):
        confusion_matrix([0, 5], [0, 0])
    with pytest.raises(ValueError):
        confusion_matrix([0, -1], [0, 0])
    with pytest.raises(ValueError):
        confusion_matrix([0, 1], [0])


##################################################################
#### tests for aggregate()
##################################################################


EMPTY_MATRIX = [[0] * 5 for _ in range(5)]


def test_aggregate_averages_the_scores_of_the_vessels():
    """
    CTA case, ground truth topcow_ct_001, empty prediction:
        L-A1A2 occlusion -> none; 5 arteries and R-TS missing -> none
    MRA case, no findings, prediction: BA severe and all veins missing:
        BA none -> severe; the veins are not scored

                    grade pairs                     accuracy        mean |error|
    BA              none -> none, none -> severe    1/2             2/2
    L-A1A2          occlusion -> none, none -> none (0 + 1) / 2     (3 + 0) / 2
    5 arteries      missing -> none, none -> none   (0 + 1) / 2     (4 + 0) / 2
    R-TS            missing -> none                 0               4
    16 others       none -> none                    1               0

    mean over the 24 vessels: accuracy 19.5/24, error (1 + 3/2 + 5 * 2 + 4)/24 = 16.5/24
    """
    ct = evaluate_case(
        NO_FINDINGS, TOPCOW_CT_001, case_id="ct", modality=CTA, gt_filename="ct.json"
    )
    mr = evaluate_case(
        {"stenoses": [stenosis("BA", "severe")], "missing": list(VENOUS_VESSELS)},
        NO_FINDINGS,
        case_id="mr",
        modality=MRA,
        gt_filename="mr.json",
    )
    aggregates = aggregate([ct, mr])

    assert aggregates["balanced_accuracy"] == 19.5 / 24
    assert aggregates["balanced_mae"] == 16.5 / 24
    assert aggregates["n_vessels_used"] == 24
    assert aggregates["n_cases"] == 2
    assert aggregates["n_cases_cta"] == 1
    assert aggregates["n_cases_mra"] == 1
    assert aggregates["n_case_vessel_pairs"] == 24 + 17

    per_vessel = aggregates["per_vessel"]
    assert list(per_vessel) == list(VESSELS)
    assert per_vessel["BA"] == {
        "n_cases": 2,
        "n_grades_used": 1,
        "balanced_accuracy": 1 / 2,
        "balanced_mae": 1,
        "rows_gt_cols_pred": [[1, 0, 1, 0, 0], *EMPTY_MATRIX[1:]],
    }
    assert per_vessel["L-A1A2"] == {
        "n_cases": 2,
        "n_grades_used": 2,
        "balanced_accuracy": 1 / 2,
        "balanced_mae": 3 / 2,
        "rows_gt_cols_pred": [
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
    }
    # a vein has the CTA case only, but counts as much as an artery
    assert per_vessel["R-TS"] == {
        "n_cases": 1,
        "n_grades_used": 1,
        "balanced_accuracy": 0,
        "balanced_mae": 4,
        "rows_gt_cols_pred": [*EMPTY_MATRIX[:4], [1, 0, 0, 0, 0]],
    }

    # all vessels together
    assert aggregates["confusion_matrix"] == {
        "labels": ["none", "moderate", "severe", "occlusion", "missing"],
        "rows_gt_cols_pred": [
            [33, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [6, 0, 0, 0, 0],
        ],
    }

    # the order of the cases does not matter
    assert aggregate([mr, ct]) == aggregates


def mra_results(*predictions):
    """the results of MRA cases without any finding in the ground truth"""
    return [
        evaluate_case(
            prediction, NO_FINDINGS, case_id=f"mr_{i}", modality=MRA, gt_filename=f"mr_{i}.json"
        )
        for i, prediction in enumerate(predictions)
    ]


def test_aggregate_vessel_with_only_none_measures_false_alarms():
    """BA is healthy in all 4 cases and gets one false occlusion;
    the other 16 arteries are healthy and never get a finding"""
    false_occlusion = {"stenoses": [stenosis("BA", "occlusion")], "missing": []}
    aggregates = aggregate(
        mra_results(NO_FINDINGS, false_occlusion, NO_FINDINGS, NO_FINDINGS)
    )

    assert aggregates["per_vessel"]["BA"] == {
        "n_cases": 4,
        "n_grades_used": 1,
        "balanced_accuracy": 3 / 4,
        "balanced_mae": 3 / 4,
        "rows_gt_cols_pred": [[3, 0, 0, 1, 0], *EMPTY_MATRIX[1:]],
    }
    assert aggregates["balanced_accuracy"] == float((16 + Fraction(3, 4)) / 17)
    assert aggregates["balanced_mae"] == float(Fraction(3, 4) / 17)


def test_aggregate_leaves_out_vessels_without_cases():
    """MRA cases only: the veins have no score, and the means are over the 17 arteries"""
    aggregates = aggregate(mra_results(NO_FINDINGS, NO_FINDINGS))

    for vessel in VENOUS_VESSELS:
        assert aggregates["per_vessel"][vessel] == {
            "n_cases": 0,
            "n_grades_used": 0,
            "balanced_accuracy": None,
            "balanced_mae": None,
            "rows_gt_cols_pred": EMPTY_MATRIX,
        }
    assert aggregates["n_vessels_used"] == 17
    assert aggregates["balanced_accuracy"] == 1
    assert aggregates["balanced_mae"] == 0
    # None becomes null: metrics.json stays valid JSON (no NaN)
    json.dumps(aggregates, allow_nan=False)


##################################################################
#### cross-check with scikit-learn
##################################################################


@pytest.mark.parametrize("seed", range(5))
def test_matches_scikit_learn(seed):
    """aggregate() on 40 random cases: confusion matrix and balanced accuracy of each
    vessel as scikit-learn computes them, balanced MAE as a direct mean of per-grade
    means, and the means of both over the vessels"""
    rng = random.Random(seed)
    results = []
    for _ in range(40):
        modality = rng.choice([CTA, MRA])
        grades = {}
        for vessel in SCORED_VESSELS[modality]:
            gt = rng.choices(range(5), weights=[80, 5, 5, 5, 5])[0]
            # mostly right, sometimes off
            pred = gt if rng.random() < 0.7 else rng.randrange(5)
            grades[vessel] = {"gt": GRADES[gt], "pred": GRADES[pred]}
        results.append({"modality": modality, "grades": grades})
    aggregates = aggregate(results)

    accuracies, maes = [], []
    for vessel in VESSELS:
        pairs = [r["grades"][vessel] for r in results if vessel in r["grades"]]
        gt = [GRADE_VALUES[pair["gt"]] for pair in pairs]
        pred = [GRADE_VALUES[pair["pred"]] for pair in pairs]
        with warnings.catch_warnings():
            # scikit-learn warns when a predicted grade never occurs in the ground truth
            warnings.simplefilter("ignore")
            accuracies.append(sklearn_metrics.balanced_accuracy_score(gt, pred))
        maes.append(
            statistics.mean(
                statistics.mean(abs(p - g) for g, p in zip(gt, pred, strict=True) if g == grade)
                for grade in set(gt)
            )
        )
        scores = aggregates["per_vessel"][vessel]
        expected_matrix = sklearn_metrics.confusion_matrix(gt, pred, labels=range(5))
        assert scores["rows_gt_cols_pred"] == expected_matrix.tolist()
        assert scores["balanced_accuracy"] == pytest.approx(accuracies[-1], abs=1e-12)
        assert scores["balanced_mae"] == pytest.approx(maes[-1], abs=1e-12)

    assert aggregates["balanced_accuracy"] == pytest.approx(
        statistics.mean(accuracies), abs=1e-12
    )
    assert aggregates["balanced_mae"] == pytest.approx(statistics.mean(maes), abs=1e-12)
