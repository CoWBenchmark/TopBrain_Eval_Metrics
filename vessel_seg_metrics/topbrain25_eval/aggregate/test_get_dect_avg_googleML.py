from aggregate_all_detection_dicts import (
    get_dect_avg,
)
from topbrain25_eval.constants import (
    MUL_CLASS_LABEL_MAP,
    SIDEROAD_COMPONENT_LABELS,
)


def test_get_dect_avg_googleML():
    ####################################################################################
    # counts from
    # https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall
    google_ml_detection_counts = {
        # A model outputs 5 TP, 6 TN, 3 FP, and 2 FN. Calculate the recall.
        "8": {"label": "R-Pcom", "TP": 5, "TN": 6, "FP": 3, "FN": 2},
        # A model outputs 3 TP, 4 TN, 2 FP, and 1 FN. Calculate the precision.
        "9": {"label": "L-Pcom", "TP": 3, "TN": 4, "FP": 2, "FN": 1},
        # Precision 0.85, Recall 0.83
        "10": {"label": "Acom", "TN": 44, "TP": 40, "FN": 8, "FP": 7},
        # Precision 0.97, Recall 0.63
        "15": {"label": "3rd-A2", "TN": 50, "TP": 30, "FN": 18, "FP": 1},
        # the rest all 2025 Precision -> 2/4; Recall -> 2/7
        "16": {"label": "3rd-A3", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "25": {"label": "R-SCA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "26": {"label": "L-SCA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "27": {"label": "R-AICA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "28": {"label": "L-AICA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "29": {"label": "R-PICA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "30": {"label": "L-PICA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "31": {"label": "R-AChA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "32": {"label": "L-AChA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "33": {"label": "R-OA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "34": {"label": "L-OA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "39": {"label": "R-ICV", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "40": {"label": "L-ICV", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "41": {"label": "R-BVR", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "42": {"label": "L-BVR", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "55": {"label": "R-MMA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
        "56": {"label": "L-MMA", "TP": 2, "TN": 0, "FP": 2, "FN": 5},
    }

    common_metrics = {
        "precision": 2 / 4,
        "recall": 2 / 7,
        "f1_score": 4 / 11,
    }

    expected = {
        # Recall is calculated as [\frac{TP}{TP+FN}=\frac{5}{7}]. = 0.714
        "8": {
            "label": "R-Pcom",
            "precision": 0.625,
            "recall": 0.7142857142857143,
            "f1_score": 0.6666666666666666,
        },
        # Precision is calculated as [\frac{TP}{TP+FP}=\frac{3}{5}]. = 0.6
        "9": {
            "label": "L-Pcom",
            "precision": 0.6,
            "recall": 0.75,
            "f1_score": 0.6666666666666666,
        },
        # Precision 0.85, Recall 0.83
        "10": {
            "label": "Acom",
            "precision": 0.851063829787234,
            "recall": 0.8333333333333334,
            "f1_score": 0.8421052631578947,
        },
        # Precision 0.97, Recall 0.63
        "15": {
            "label": "3rd-A2",
            "precision": 0.967741935483871,
            "recall": 0.625,
            "f1_score": 0.759493670886076,
        },
    }

    # Classes with identical metrics
    for key, label in {
        "16": "3rd-A3",
        "25": "R-SCA",
        "26": "L-SCA",
        "27": "R-AICA",
        "28": "L-AICA",
        "29": "R-PICA",
        "30": "L-PICA",
        "31": "R-AChA",
        "32": "L-AChA",
        "33": "R-OA",
        "34": "L-OA",
        "39": "R-ICV",
        "40": "L-ICV",
        "41": "R-BVR",
        "42": "L-BVR",
        "55": "R-MMA",
        "56": "L-MMA",
    }.items():
        expected[key] = {"label": label, **common_metrics}

    # L = [0.625, 0.6, 0.851063829787234, 0.967741935483871] + [2 / 4] * 17
    expected["precision"] = {
        "mean": 0.5497050364414813,
        "std": 0.12262426684300014,
    }

    # L = [0.7142857142857143, 0.75, 0.8333333333333334, 0.625] + [2 / 7] * 17
    expected["recall"] = {
        "mean": 0.37046485260770967,
        "std": 0.17773713612914838,
    }

    # L = [0.6666666666666666, 0.6666666666666666, 0.8421052631578947, 0.759493670886076] + [4 / 11] * 17
    expected["f1_score"] = {
        "mean": 0.4341309737712136,
        "std": 0.14879371040890943,
    }

    actual = get_dect_avg(
        google_ml_detection_counts,
        SIDEROAD_COMPONENT_LABELS,
        MUL_CLASS_LABEL_MAP,
    )

    assert actual == expected
