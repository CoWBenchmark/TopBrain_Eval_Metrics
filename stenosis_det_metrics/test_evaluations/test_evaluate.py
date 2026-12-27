"""
End-to-end tests of evaluate.py on the four synthetic cases in test_evaluations/:

    ground-truth/                   the ground truth, one JSON per case
    predictions/                    the predictions, with the same file names
    docker-input/                   the same predictions as Grand Challenge provides them:
                                    predictions.json and <job pk>/output/head-vessel-stenosis-detection.json
    output/expected_metrics.json    the metrics.json that every mode must write

Case by case (ground truth -> prediction, vessels not listed are none -> none):

    synthetic_ct_001 (CTA, 24 vessels)
        BA moderate -> moderate; R-P1P2 occlusion + moderate -> severe;
        L-M1 severe -> severe; L-A1A2 missing -> missing; L-TS none -> moderate
    synthetic_ct_002 (CTA, 24 vessels)
        no findings; R-VA none -> severe, VoG none -> occlusion, R-OA none -> missing
    synthetic_mr_003 (MRA, 17 arteries)
        L-VA occlusion + severe -> occlusion; R-M2 moderate -> occlusion;
        L-OA missing -> occlusion and missing; R-OA missing -> none;
        the prediction lists all 7 veins as missing, which is not scored on MRA
    synthetic_mr_004 (MRA, 17 arteries)
        BA severe -> moderate; L-ICA-C1-C5 moderate -> moderate;
        the prediction has no "missing" list, and a SSS occlusion that is not scored

Run from example_evaluation_method/:
    python -m pytest
"""

import json
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app
import evaluate
from helpers import PredictionProcessingError
from stenosis_metrics import VENOUS_VESSELS, VESSELS

TEST_DIR = Path(__file__).parent
METHOD_DIR = TEST_DIR.parent
EVALUATE_PY = METHOD_DIR / "evaluate.py"
COMPARE_PY = METHOD_DIR / "compare_docker_metrics.py"
EXPECTED_METRICS = TEST_DIR / "output" / "expected_metrics.json"
DOCKER_INPUT = TEST_DIR / "docker-input"

CASE_IDS = ["synthetic_ct_001", "synthetic_ct_002", "synthetic_mr_003", "synthetic_mr_004"]


@pytest.fixture(autouse=True)
def few_workers(monkeypatch):
    monkeypatch.setenv("GRAND_CHALLENGE_MAX_WORKERS", "2")


@pytest.fixture(scope="module")
def expected_metrics():
    with EXPECTED_METRICS.open() as f:
        return json.load(f)


def copy_local_fixtures(target):
    """predictions/ and ground-truth/ in a fresh folder, to run the local mode in"""
    shutil.copytree(TEST_DIR / "predictions", target / "predictions")
    shutil.copytree(TEST_DIR / "ground-truth", target / "ground-truth")
    return target


def run_local(base_path):
    """python evaluate.py --base_path <base_path>, as a user would run it"""
    return subprocess.run(
        [sys.executable, str(EVALUATE_PY), "--base_path", str(base_path)],
        capture_output=True,
        text=True,
    )


def make_ground_truth_dir(target, case_ids=CASE_IDS):
    """the ground-truth tarball as Grand Challenge extracts it: stenosis/<case id>.json"""
    (target / "stenosis").mkdir(parents=True)
    for case_id in case_ids:
        shutil.copy(
            TEST_DIR / "ground-truth" / f"{case_id}.json", target / "stenosis"
        )
    return target


def run_grand_challenge_mode(tmp_path, input_dir=DOCKER_INPUT, case_ids=CASE_IDS):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    evaluate.main(
        input_dir=input_dir,
        output_dir=output_dir,
        ground_truth_dir=make_ground_truth_dir(tmp_path / "ground_truth", case_ids),
    )
    with (output_dir / "metrics.json").open() as f:
        return json.load(f)


@pytest.fixture(scope="module")
def local_metrics(tmp_path_factory):
    """Run evaluate.py --base_path on a copy of the fixtures; yield metrics.json"""
    base_path = copy_local_fixtures(tmp_path_factory.mktemp("local"))
    process = run_local(base_path)
    assert process.returncode == 0, process.stdout + process.stderr

    with (base_path / "output" / "metrics.json").open() as f:
        return json.load(f)


@pytest.fixture(scope="module")
def grand_challenge_metrics(tmp_path_factory):
    """Run main() on docker-input/ as on Grand Challenge, without Docker"""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("GRAND_CHALLENGE_MAX_WORKERS", "2")
        return run_grand_challenge_mode(tmp_path_factory.mktemp("grand_challenge"))


def get_result(results, case_id):
    return next(r for r in results if r["case_id"] == case_id)


def findings(result):
    """{vessel: (gt grade, predicted grade)} of the vessels that are not none -> none"""
    return {
        vessel: (grades["gt"], grades["pred"])
        for vessel, grades in result["grades"].items()
        if grades != {"gt": "none", "pred": "none"}
    }


##################################################################
#### the same metrics.json in every mode
##################################################################


def test_local_mode_matches_expected_metrics(local_metrics, expected_metrics):
    assert local_metrics == expected_metrics


def test_grand_challenge_mode_matches_expected_metrics(
    grand_challenge_metrics, expected_metrics
):
    assert grand_challenge_metrics == expected_metrics


def test_invoke_endpoint(tmp_path, monkeypatch, expected_metrics):
    """POST /invoke, the way Grand Challenge starts the evaluation"""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    monkeypatch.setattr(evaluate, "INPUT_DIRECTORY", DOCKER_INPUT)
    monkeypatch.setattr(evaluate, "OUTPUT_DIRECTORY", output_dir)
    monkeypatch.setattr(
        evaluate, "GROUND_TRUTH_DIRECTORY", make_ground_truth_dir(tmp_path / "gt")
    )

    with TestClient(app.app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/invoke").status_code == 201

    with (output_dir / "metrics.json").open() as f:
        assert json.load(f) == expected_metrics


def test_metrics_json_has_one_line_per_confusion_matrix_row(tmp_path):
    metrics = {
        "results": [{"gt_filename": "scan [1,  2].json", "n_correct": 24}],
        "confusion_matrix": {
            "labels": ["none", "moderate"],
            "rows_gt_cols_pred": [[3, 1], [0, 2]],
        },
    }
    evaluate.write_metrics(metrics=metrics, output_dir=tmp_path)

    assert (tmp_path / "metrics.json").read_text() == """\
{
    "results": [
        {
            "gt_filename": "scan [1,  2].json",
            "n_correct": 24
        }
    ],
    "confusion_matrix": {
        "labels": ["none", "moderate"],
        "rows_gt_cols_pred": [
            [3, 1],
            [0, 2]
        ]
    }
}
"""


def test_docker_input_holds_the_same_predictions():
    """docker-input/ must stay a copy of predictions/, so that both modes see the same data"""
    with (DOCKER_INPUT / "predictions.json").open() as f:
        jobs = json.load(f)

    case_ids = []
    for job in jobs:
        image_name = job["inputs"][0]["image"]["name"]
        case_id = evaluate.case_id_from_filename(image_name)
        case_ids.append(case_id)
        job_output = (
            DOCKER_INPUT / job["pk"] / "output" / "head-vessel-stenosis-detection.json"
        )
        local_prediction = TEST_DIR / "predictions" / f"{case_id}.json"
        assert job_output.read_bytes() == local_prediction.read_bytes(), case_id

    assert sorted(case_ids) == CASE_IDS


##################################################################
#### hand-computed results
##################################################################


def test_per_case_results(local_metrics):
    results = local_metrics["results"]
    assert [r["case_id"] for r in results] == CASE_IDS

    result = get_result(results, "synthetic_ct_001")
    assert result["modality"] == "CTA"
    assert result["gt_filename"] == "synthetic_ct_001.json"
    assert findings(result) == {
        "BA": ("moderate", "moderate"),
        "R-P1P2": ("occlusion", "severe"),
        "L-M1": ("severe", "severe"),
        "L-A1A2": ("missing", "missing"),
        "L-TS": ("none", "moderate"),
    }
    assert (result["n_vessels"], result["n_correct"]) == (24, 22)

    result = get_result(results, "synthetic_ct_002")
    assert findings(result) == {
        "R-VA": ("none", "severe"),
        "VoG": ("none", "occlusion"),
        "R-OA": ("none", "missing"),
    }
    assert (result["n_vessels"], result["n_correct"]) == (24, 21)

    result = get_result(results, "synthetic_mr_003")
    assert result["modality"] == "MRA"
    assert findings(result) == {
        "L-VA": ("occlusion", "occlusion"),
        "R-M2": ("moderate", "occlusion"),
        "L-OA": ("missing", "missing"),
        "R-OA": ("missing", "none"),
    }
    assert (result["n_vessels"], result["n_correct"]) == (17, 15)
    # the veins listed as missing are not scored on MRA
    assert "VoG" not in result["grades"]

    result = get_result(results, "synthetic_mr_004")
    assert findings(result) == {
        "BA": ("severe", "moderate"),
        "L-ICA-C1-C5": ("moderate", "moderate"),
    }
    assert (result["n_vessels"], result["n_correct"]) == (17, 16)


def test_aggregates(local_metrics):
    """
    The 7 vessels with a wrong grade (arteries have 4 cases, veins the 2 CTA cases):

            ground truth -> prediction            accuracy             mean |error|
    BA      none -> none (2), moderate ->
            moderate, severe -> moderate          (1+1+0)/3 = 2/3      (0+0+1)/3 = 1/3
    R-P1P2  none -> none (3), occlusion -> severe   (1+0)/2 = 1/2        (0+1)/2 = 1/2
    R-M2    none -> none (3), moderate -> occl.     (1+0)/2 = 1/2        (0+2)/2 = 1
    R-VA    none -> none (3), none -> severe                  3/4                  2/4
    R-OA    none -> none (2), none -> missing,
            missing -> none                       (2/3+0)/2 = 1/3      (4/3+4)/2 = 8/3
    VoG     none -> none, none -> occlusion                   1/2                  3/2
    L-TS    none -> none, none -> moderate                    1/2                  1/2

    The other 17 vessels have accuracy 1 and error 0, so the means over the 24 vessels
    are (17 + 15/4) / 24 = 83/96 and 7/24.
    """
    aggregates = local_metrics["aggregates"]
    per_vessel = aggregates["per_vessel"]

    wrong = {
        "BA": (Fraction(2, 3), Fraction(1, 3)),
        "R-P1P2": (Fraction(1, 2), Fraction(1, 2)),
        "R-M2": (Fraction(1, 2), Fraction(1)),
        "R-VA": (Fraction(3, 4), Fraction(1, 2)),
        "R-OA": (Fraction(1, 3), Fraction(8, 3)),
        "VoG": (Fraction(1, 2), Fraction(3, 2)),
        "L-TS": (Fraction(1, 2), Fraction(1, 2)),
    }
    # vessels with one finding in the ground truth, so "none" and one other grade
    one_finding = ["R-P1P2", "L-M1", "L-A1A2", "R-M2", "L-VA", "R-OA", "L-OA", "L-ICA-C1-C5"]
    n_grades_used = {"BA": 3, **dict.fromkeys(one_finding, 2)}

    assert list(per_vessel) == list(VESSELS)
    for vessel, scores in per_vessel.items():
        accuracy, mae = wrong.get(vessel, (1, 0))
        assert scores["balanced_accuracy"] == float(accuracy), vessel
        assert scores["balanced_mae"] == float(mae), vessel
        assert scores["n_cases"] == (2 if vessel in VENOUS_VESSELS else 4), vessel
        assert scores["n_grades_used"] == n_grades_used.get(vessel, 1), vessel
    assert per_vessel["R-OA"]["rows_gt_cols_pred"] == [
        [2, 0, 0, 0, 1],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
    ]

    assert aggregates["balanced_accuracy"] == 83 / 96
    assert aggregates["balanced_mae"] == 7 / 24
    assert aggregates["n_vessels_used"] == 24
    assert aggregates["n_cases"] == 4
    assert aggregates["n_cases_cta"] == 2
    assert aggregates["n_cases_mra"] == 2
    assert aggregates["n_case_vessel_pairs"] == 2 * 24 + 2 * 17

    # all vessels together
    assert aggregates["confusion_matrix"] == {
        "labels": ["none", "moderate", "severe", "occlusion", "missing"],
        "rows_gt_cols_pred": [
            [68, 1, 1, 1, 1],
            [0, 2, 0, 1, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [1, 0, 0, 0, 2],
        ],
    }


##################################################################
#### Grand Challenge mode: problems
##################################################################


def test_grand_challenge_mode_needs_every_ground_truth(tmp_path):
    with pytest.raises(evaluate.EvaluationError) as error:
        run_grand_challenge_mode(tmp_path, case_ids=CASE_IDS[1:])

    message = str(error.value)
    assert "no ground truth" in message
    assert "synthetic_ct_001.json" in message
    assert "'synthetic_ct_001_0000.nii.gz'" in message


def test_grand_challenge_mode_warns_about_unused_ground_truth(tmp_path, caplog):
    """ground truth without an algorithm job is reported, not evaluated"""
    input_dir = tmp_path / "input"
    shutil.copytree(DOCKER_INPUT, input_dir)
    jobs = json.loads((input_dir / "predictions.json").read_text())
    kept = [j for j in jobs if j["inputs"][0]["image"]["name"] != "synthetic_ct_002_0000.mha"]
    (input_dir / "predictions.json").write_text(json.dumps(kept))

    metrics = run_grand_challenge_mode(tmp_path, input_dir=input_dir)

    aggregates = metrics["aggregates"]
    assert aggregates["n_cases"] == 3
    assert aggregates["n_cases_cta"] == 1
    assert aggregates["n_cases_mra"] == 2
    assert aggregates["n_case_vessel_pairs"] == 24 + 2 * 17
    assert "['synthetic_ct_002.json']" in caplog.text


def test_grand_challenge_mode_rejects_two_jobs_for_one_case(tmp_path):
    input_dir = tmp_path / "input"
    shutil.copytree(DOCKER_INPUT, input_dir)
    jobs = json.loads((input_dir / "predictions.json").read_text())
    jobs[0]["inputs"][0]["image"]["name"] = jobs[1]["inputs"][0]["image"]["name"]
    jobs[0]["inputs"][0]["socket"] = jobs[1]["inputs"][0]["socket"]
    (input_dir / "predictions.json").write_text(json.dumps(jobs))

    with pytest.raises(evaluate.EvaluationError, match="are both case synthetic_ct_001"):
        run_grand_challenge_mode(tmp_path, input_dir=input_dir)


@pytest.mark.parametrize(
    "content, message",
    [
        (
            json.dumps({"stenoses": [{"vessel": "BA", "grade": "Severe"}], "missing": []}),
            "unknown grade 'Severe'",
        ),
        ('{"stenoses": [}', "head-vessel-stenosis-detection.json is not valid JSON"),
    ],
)
def test_grand_challenge_mode_fails_on_invalid_prediction(tmp_path, capfd, content, message):
    input_dir = tmp_path / "input"
    shutil.copytree(DOCKER_INPUT, input_dir)
    jobs = json.loads((input_dir / "predictions.json").read_text())
    pk = jobs[0]["pk"]
    output_file = input_dir / pk / "output" / "head-vessel-stenosis-detection.json"
    output_file.write_text(content)

    with pytest.raises(PredictionProcessingError):
        run_grand_challenge_mode(tmp_path, input_dir=input_dir)

    # the traceback of the failing job names the job, the case and the problem
    stderr = capfd.readouterr().err
    assert f"Error in prediction: {pk}" in stderr
    assert f"prediction of job {pk} (case synthetic_mr_004): " in stderr
    assert message in stderr


def test_grand_challenge_mode_fails_if_a_job_is_not_scored(tmp_path, monkeypatch):
    """run_prediction_processing() returns what it has, without an error, if the
    process that hands the jobs to the workers stops early"""

    def score_only_the_first_job(*, fn, predictions):
        return [fn(predictions[0])]

    monkeypatch.setattr(evaluate, "run_prediction_processing", score_only_the_first_job)

    with pytest.raises(
        evaluate.EvaluationError,
        match=(
            r"1 case result\(s\) for 4 algorithm job\(s\): not scored "
            r"\['synthetic_ct_001', 'synthetic_ct_002', 'synthetic_mr_003'\]"
        ),
    ):
        run_grand_challenge_mode(tmp_path)
    assert not (tmp_path / "output" / "metrics.json").exists()


def test_check_every_job_scored():
    jobs = [{"case_id": "a"}, {"case_id": "b"}]
    evaluate.check_every_job_scored(jobs, [{"case_id": "b"}, {"case_id": "a"}])

    with pytest.raises(evaluate.EvaluationError, match=r"not scored \['b'\], unexpected \['a'\]"):
        evaluate.check_every_job_scored(jobs, [{"case_id": "a"}, {"case_id": "a"}])


##################################################################
#### local mode: problems
##################################################################


def assert_local_mode_fails(base_path, message):
    process = run_local(base_path)
    assert process.returncode == 1
    assert message in process.stdout + process.stderr
    assert not (base_path / "output" / "metrics.json").exists()


def test_local_mode_needs_as_many_predictions_as_ground_truths(tmp_path):
    base_path = copy_local_fixtures(tmp_path)
    (base_path / "predictions" / "synthetic_mr_004.json").unlink()

    assert_local_mode_fails(base_path, "3 prediction file(s)")


def test_local_mode_rejects_misaligned_pairs(tmp_path):
    """sorted pairing must not pair a CTA ground truth with an MRA prediction"""
    base_path = copy_local_fixtures(tmp_path)
    predictions = base_path / "predictions"
    # names that are not case ids, so that only the modalities show the misalignment
    for path in list(predictions.iterdir()):
        path.rename(predictions / f"pred_{path.name}")
    (predictions / "pred_synthetic_ct_001.json").rename(predictions / "pred_zz_ct_001.json")

    assert_local_mode_fails(
        base_path,
        "Ground truth synthetic_ct_002.json (CTA) is paired with prediction "
        "pred_synthetic_mr_003.json (MRA)",
    )


def test_local_mode_rejects_pairs_named_after_other_cases(tmp_path):
    """the same file names in differently named subfolders sort in another order"""
    base_path = copy_local_fixtures(tmp_path)
    predictions = base_path / "predictions"
    for subfolder, case_id in (("b", "synthetic_ct_001"), ("a", "synthetic_ct_002")):
        (predictions / subfolder).mkdir()
        (predictions / f"{case_id}.json").rename(predictions / subfolder / f"{case_id}.json")

    assert_local_mode_fails(
        base_path,
        "Ground truth synthetic_ct_001.json is paired with prediction "
        "a/synthetic_ct_002.json, which has the name of another case",
    )


def test_local_mode_pairs_files_in_the_same_subfolders(tmp_path, expected_metrics):
    base_path = copy_local_fixtures(tmp_path)
    for folder in ("predictions", "ground-truth"):
        for case_id, subfolder in zip(CASE_IDS, ("b", "a", "b", "a"), strict=True):
            (base_path / folder / subfolder).mkdir(exist_ok=True)
            (base_path / folder / f"{case_id}.json").rename(
                base_path / folder / subfolder / f"{case_id}.json"
            )

    process = run_local(base_path)

    assert process.returncode == 0, process.stdout + process.stderr
    metrics = json.loads((base_path / "output" / "metrics.json").read_text())
    assert metrics["aggregates"] == expected_metrics["aggregates"]
    assert [r["gt_filename"] for r in metrics["results"]] == [
        "b/synthetic_ct_001.json",
        "a/synthetic_ct_002.json",
        "b/synthetic_mr_003.json",
        "a/synthetic_mr_004.json",
    ]


def test_local_mode_case_id_is_the_ground_truth_file_name(tmp_path):
    """only Grand Challenge image names lose a trailing _0000, ground-truth file names do not"""
    for folder in ("predictions", "ground-truth"):
        (tmp_path / folder).mkdir()
        shutil.copy(
            TEST_DIR / folder / "synthetic_ct_001.json", tmp_path / folder / "case_ct_0000.json"
        )

    process = run_local(tmp_path)

    assert process.returncode == 0, process.stdout + process.stderr
    metrics = json.loads((tmp_path / "output" / "metrics.json").read_text())
    assert [r["case_id"] for r in metrics["results"]] == ["case_ct_0000"]


def test_local_mode_needs_the_modality_in_file_names(tmp_path):
    base_path = tmp_path
    for folder in ("predictions", "ground-truth"):
        (base_path / folder).mkdir()
        shutil.copy(
            TEST_DIR / folder / "synthetic_ct_001.json", base_path / folder / "case1.json"
        )

    assert_local_mode_fails(base_path, "Cannot tell whether case1.json is CTA or MRA")


def test_local_mode_rejects_invalid_prediction(tmp_path):
    base_path = copy_local_fixtures(tmp_path)
    (base_path / "predictions" / "synthetic_ct_002.json").write_text(
        json.dumps({"stenoses": [{"vessel": "L-ACA", "grade": "severe"}], "missing": []})
    )

    assert_local_mode_fails(
        base_path, "prediction synthetic_ct_002.json: stenoses[0]: unknown vessel 'L-ACA'"
    )


def test_local_mode_rejects_invalid_json(tmp_path):
    base_path = copy_local_fixtures(tmp_path)
    (base_path / "predictions" / "synthetic_ct_002.json").write_text('{"stenoses": [}')

    assert_local_mode_fails(base_path, "synthetic_ct_002.json is not valid JSON")


def test_local_mode_rejects_a_file_that_is_not_utf8(tmp_path):
    base_path = copy_local_fixtures(tmp_path)
    (base_path / "predictions" / "synthetic_ct_002.json").write_bytes(b"\xff")

    assert_local_mode_fails(
        base_path, "synthetic_ct_002.json is not valid JSON: 'utf-8' codec can't decode"
    )


def test_local_mode_failure_removes_an_earlier_metrics_json(tmp_path):
    base_path = copy_local_fixtures(tmp_path)
    assert run_local(base_path).returncode == 0
    assert (base_path / "output" / "metrics.json").exists()

    (base_path / "predictions" / "synthetic_ct_002.json").write_text("{")

    assert_local_mode_fails(base_path, "synthetic_ct_002.json is not valid JSON")


def test_local_mode_without_predictions(tmp_path):
    shutil.copytree(TEST_DIR / "ground-truth", tmp_path / "ground-truth")

    assert_local_mode_fails(tmp_path, "predictions not found")


##################################################################
#### file names
##################################################################


@pytest.mark.parametrize(
    "name, case_id",
    [
        ("topcow_ct_101_0000.nii.gz", "topcow_ct_101"),
        ("topcow_mr_101_0000.mha", "topcow_mr_101"),
        ("topcow_mr_101.mha", "topcow_mr_101"),
        ("topcow_ct_101.json", "topcow_ct_101"),
        ("TOPCOW_CT_101_0000.NII.GZ", "TOPCOW_CT_101"),
        ("topcow_ct_101", "topcow_ct_101"),
        ("topcow_ct_1000.nii.gz", "topcow_ct_1000"),
    ],
)
def test_case_id_from_filename(name, case_id):
    assert evaluate.case_id_from_filename(name) == case_id


@pytest.mark.parametrize(
    "name, modality",
    [
        ("topcow_ct_001.json", "CTA"),
        ("topcow_mr_012.json", "MRA"),
        ("TopCoW-MR-012.json", "MRA"),
        ("ct/case_001.json", "CTA"),
        ("mr/ct/case_001.json", "CTA"),  # the nearest folder counts
        ("ct/scan_mr_01.json", "MRA"),  # the file name wins over the folders
        ("ct-mr/case_mr_01.json", "MRA"),
        ("case_cta_1.json", "CTA"),
        ("case_mra_1.json", "MRA"),
        ("case1.json", None),
        ("director_1.json", None),
    ],
)
def test_modality_from_filename(name, modality):
    assert evaluate.modality_from_filename(name) == modality


@pytest.mark.parametrize("name", ["scan_ct_mr_1.json", "ct-mr/case_1.json"])
def test_modality_from_filename_rejects_both_words(name):
    with pytest.raises(evaluate.EvaluationError, match="has both a CTA and an MRA word"):
        evaluate.modality_from_filename(name)


##################################################################
#### compare_docker_metrics.py
##################################################################


def run_compare(actual, expected):
    return subprocess.run(
        [sys.executable, str(COMPARE_PY), str(actual), str(expected)],
        capture_output=True,
        text=True,
    )


def test_compare_ignores_the_order_of_results(tmp_path, expected_metrics):
    shuffled = dict(expected_metrics, results=expected_metrics["results"][::-1])
    actual = tmp_path / "metrics.json"
    actual.write_text(json.dumps(shuffled))

    process = run_compare(actual, EXPECTED_METRICS)
    assert process.returncode == 0, process.stdout
    assert "[PASS]" in process.stdout


def test_compare_reports_differences(tmp_path, expected_metrics):
    changed = json.loads(json.dumps(expected_metrics))
    changed["aggregates"]["balanced_accuracy"] = 0.5
    actual = tmp_path / "metrics.json"
    actual.write_text(json.dumps(changed))

    process = run_compare(actual, EXPECTED_METRICS)
    assert process.returncode == 1
    assert "[MISMATCH]" in process.stdout
    assert '+    "balanced_accuracy": 0.5' in process.stdout


def test_compare_tells_json_types_apart(tmp_path, expected_metrics):
    """true == 1 in Python, but not in metrics.json"""
    changed = json.loads(json.dumps(expected_metrics))
    changed["aggregates"]["confusion_matrix"]["rows_gt_cols_pred"][0][1] = True
    actual = tmp_path / "metrics.json"
    actual.write_text(json.dumps(changed))

    process = run_compare(actual, EXPECTED_METRICS)
    assert process.returncode == 1
    assert "[MISMATCH]" in process.stdout
    added = [line[1:].strip() for line in process.stdout.splitlines() if line.startswith("+ ")]
    assert added == ["true,"]


def test_compare_rejects_a_file_that_is_not_metrics(tmp_path, expected_metrics):
    """the same key-value pairs as a list are not a metrics.json"""
    actual = tmp_path / "metrics.json"
    actual.write_text(json.dumps(list(expected_metrics.items())))

    process = run_compare(actual, EXPECTED_METRICS)
    assert process.returncode == 1
    assert "[MISMATCH]" in process.stdout
    assert "expected a JSON object" in process.stdout
