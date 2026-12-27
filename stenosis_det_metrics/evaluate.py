"""
Evaluation method of the TopBrain 2026 stenosis detection track.

It compares each case's predicted head-vessel-stenosis-detection.json with the
case's ground truth and writes metrics.json. The metric itself is in
stenosis_metrics.py. There are two ways to run it.

On Grand Challenge (and in ./do_test_run.sh), app.py calls main() when
POST /invoke is hit. main() reads /input/predictions.json, which lists the
algorithm jobs of the submission. For each job it reads the prediction from
/input/<job pk>/output/head-vessel-stenosis-detection.json and the ground truth
from /opt/ml/input/data/ground_truth/stenosis/<case id>.json, where <case id>
is the name of the job's input image without its extension and without a
trailing _0000 (topcow_ct_101_0000.nii.gz -> topcow_ct_101.json). The job's
input socket gives the modality (CTA or MRA), which decides the scored vessels.
It writes /output/metrics.json.

Locally, without Docker:

    python evaluate.py --base_path <dir>

reads the JSON files in <dir>/predictions/ and <dir>/ground-truth/, pairs them
in sorted path order and writes <dir>/output/metrics.json. Here the file names
give the modality: "ct" or "mr" must be a separate word of the file name, as in
topcow_ct_001.json, or else of a folder name, as in ct/001.json.
"""

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path, PurePosixPath

from helpers import run_prediction_processing, setup_logger, tree, is_docker
from stenosis_metrics import CTA, MRA, StenosisFormatError, aggregate, evaluate_case

logger = logging.getLogger("evaluate")

INPUT_DIRECTORY = Path("/input")
OUTPUT_DIRECTORY = Path("/output")
# Grand Challenge extracts the ground-truth tarball of the phase here,
GROUND_TRUTH_DIRECTORY = Path("/opt/ml/input/data/ground_truth")
# and the tarball holds one <case id>.json per case in this folder
GROUND_TRUTH_SUBDIRECTORY = "stenosis"

OUTPUT_SOCKET = "head-vessel-stenosis-detection"
# The input sockets of each interface of the phase, and their modality
INTERFACE_MODALITIES = {
    ("head-ct-angiography",): CTA,
    ("head-mr-angiography",): MRA,
}

# Removed from image and JSON file names to get the case id
FILE_EXTENSIONS = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd", ".tiff", ".tif", ".json")
CHANNEL_SUFFIX = "_0000"

# Words of a local file name that give its modality
MODALITY_WORDS = {"ct": CTA, "cta": CTA, "mr": MRA, "mra": MRA}

# Files that Grand Challenge puts next to outputs, never predictions
NOT_PREDICTIONS = {"predictions.json", "inputs.json"}


class EvaluationError(Exception):
    """The submission or the ground truth cannot be evaluated as given."""


# ---------------------------------------------------------------------------
# Grand Challenge
# ---------------------------------------------------------------------------


def main(input_dir=None, output_dir=None, ground_truth_dir=None):
    """Evaluate a Grand Challenge submission: predictions.json in, metrics.json out.

    The folders default to where Grand Challenge puts them; tests pass others.
    """
    input_dir = Path(input_dir or INPUT_DIRECTORY)
    output_dir = Path(output_dir or OUTPUT_DIRECTORY)
    ground_truth_dir = Path(ground_truth_dir or GROUND_TRUTH_DIRECTORY)

    setup_logger(
        # Optionally: change this to the more verbose DEBUG
        level=logging.INFO,
    )
    log_inputs(input_dir)

    # predictions.json lists the algorithm jobs of this submission, in no particular order
    predictions = load_json_file(location=input_dir / "predictions.json")
    jobs = match_jobs(
        predictions,
        input_dir=input_dir,
        gt_dir=ground_truth_dir / GROUND_TRUTH_SUBDIRECTORY,
    )

    # Use concurrent workers; the results come back in the order they complete
    results = run_prediction_processing(fn=process, predictions=jobs)
    check_every_job_scored(jobs, results)

    metrics = compile_metrics(results)
    write_metrics(metrics=metrics, output_dir=output_dir)
    log_summary(metrics)
    return 0


def match_jobs(predictions, *, input_dir, gt_dir):
    """Find the modality, prediction file and ground-truth file of each algorithm job.

    Fails, listing every problem at once, if a job has an unknown interface,
    its output file or its ground truth is absent, or two jobs are the same case.
    """
    if not predictions:
        raise EvaluationError("predictions.json lists no algorithm jobs")

    jobs, problems = [], []
    pk_of_case = {}
    for job in predictions:
        pk = job["pk"]
        interface = get_interface_key(job)
        if interface not in INTERFACE_MODALITIES:
            problems.append(f"job {pk}: unexpected input socket(s) {list(interface)}")
            continue
        modality = INTERFACE_MODALITIES[interface]
        image_name = get_image_name(values=job["inputs"], slug=interface[0])
        case_id = case_id_from_filename(image_name)
        prediction_path = get_file_location(
            input_dir=input_dir,
            job_pk=pk,
            values=job["outputs"],
            slug=OUTPUT_SOCKET,
        )
        gt_path = gt_dir / f"{case_id}.json"
        logger.info(f"Job {pk}: {image_name} -> case {case_id} ({modality})")

        if case_id in pk_of_case:
            problems.append(
                f"jobs {pk_of_case[case_id]} and {pk} are both case {case_id}"
            )
        pk_of_case.setdefault(case_id, pk)
        if not prediction_path.is_file():
            problems.append(
                f"job {pk} (case {case_id}): output file {prediction_path} not found"
            )
        if not gt_path.is_file():
            problems.append(
                f"job {pk}: no ground truth {gt_path} for image {image_name!r}"
            )

        jobs.append(
            {
                "pk": pk,
                "case_id": case_id,
                "modality": modality,
                "prediction_path": prediction_path,
                "gt_path": gt_path,
            }
        )

    if problems:
        raise EvaluationError(
            "Cannot evaluate this submission:\n  " + "\n  ".join(problems)
        )

    unmatched = sorted(
        path.name
        for path in gt_dir.glob("*.json")
        if path.stem not in pk_of_case
    )
    if unmatched:
        logger.warning(
            f"{len(unmatched)} ground-truth file(s) have no algorithm job and are "
            f"not evaluated: {unmatched}"
        )
    return jobs


def check_every_job_scored(jobs, results):
    """Fail unless there is exactly one result per job.

    run_prediction_processing() returns the results it has, without an error,
    if the process that hands the jobs to the workers stops early.
    """
    expected = Counter(job["case_id"] for job in jobs)
    scored = Counter(result["case_id"] for result in results)
    if scored != expected:
        raise EvaluationError(
            f"{len(results)} case result(s) for {len(jobs)} algorithm job(s): "
            f"not scored {sorted((expected - scored).elements())}, "
            f"unexpected {sorted((scored - expected).elements())}"
        )


def process(job):
    """Score one algorithm job, as matched by match_jobs() (runs in a worker process)."""
    # Worker processes start without the logging set-up of the main process
    # (Python 3.14 starts them with "forkserver", not "fork")
    setup_logger(level=logging.INFO)

    # The prediction's path only names the job, so name the case too
    prediction_source = f"prediction of job {job['pk']} (case {job['case_id']})"
    result = evaluate_case(
        load_json_file(location=job["prediction_path"], source=prediction_source),
        load_json_file(location=job["gt_path"]),
        case_id=job["case_id"],
        modality=job["modality"],
        gt_filename=job["gt_path"].name,
        prediction_source=prediction_source,
    )
    logger.info(
        f"Case {result['case_id']}: {result['n_correct']}/{result['n_vessels']} "
        "vessels graded right"
    )
    return result


def log_inputs(input_dir):
    # Just for convenience, in the logs you can then see what files you have to work with
    logger.info("Input Files:")
    for line in tree(input_dir):
        logger.info(line)


def get_interface_key(job):
    # Each interface has a unique key that is the set of socket slugs given as input
    socket_slugs = [sv["socket"]["slug"] for sv in job["inputs"]]
    return tuple(sorted(socket_slugs))


def get_image_name(*, values, slug):
    # This tells us the user-provided name of the input or output image
    for value in values:
        if value["socket"]["slug"] == slug:
            return value["image"]["name"]

    raise RuntimeError(f"Image with interface {slug} not found!")


def get_interface_relative_path(*, values, slug):
    # Gets the location of the interface relative to the input or output
    for value in values:
        if value["socket"]["slug"] == slug:
            return value["socket"]["relative_path"]

    raise RuntimeError(f"Value with interface {slug} not found!")


def get_file_location(*, input_dir, job_pk, values, slug):
    # Where a job's output file will be located in the evaluation container
    relative_path = get_interface_relative_path(values=values, slug=slug)
    return input_dir / job_pk / "output" / relative_path


# ---------------------------------------------------------------------------
# Local evaluation, without Docker
# ---------------------------------------------------------------------------


def evaluate_local(base_path):
    """Evaluate <base_path>/predictions/ against <base_path>/ground-truth/.

    Writes <base_path>/output/metrics.json and returns the metrics.
    """
    base_path = Path(base_path)
    pred_dir = base_path / "predictions"
    gt_dir = base_path / "ground-truth"
    output_dir = base_path / "output"
    # A metrics.json of an earlier run must not survive a failed run
    (output_dir / "metrics.json").unlink(missing_ok=True)

    pred_paths = list_json_files(pred_dir)
    gt_paths = list_json_files(gt_dir)
    if len(pred_paths) != len(gt_paths):
        raise EvaluationError(
            f"{len(pred_paths)} prediction file(s) in {pred_dir} but "
            f"{len(gt_paths)} ground-truth file(s) in {gt_dir}: files are paired "
            "in sorted order, so both folders must hold the same cases"
        )

    # The case id is the ground-truth file name without .json
    gt_case_ids = {path.stem for path in gt_paths}
    results = []
    for gt_path, pred_path in zip(gt_paths, pred_paths, strict=True):
        gt_name = gt_path.relative_to(gt_dir).as_posix()
        pred_name = pred_path.relative_to(pred_dir).as_posix()
        if pred_path.stem in gt_case_ids and pred_path.stem != gt_path.stem:
            raise EvaluationError(
                f"Ground truth {gt_name} is paired with prediction {pred_name}, "
                "which has the name of another case: files are paired in sorted "
                "path order, so give both folders the same layout"
            )
        modality = modality_of_pair(gt_name=gt_name, pred_name=pred_name)
        logger.info(f"{gt_name} <-> {pred_name} ({modality})")
        results.append(
            evaluate_case(
                load_json_file(location=pred_path),
                load_json_file(location=gt_path),
                case_id=gt_path.stem,
                modality=modality,
                gt_filename=gt_name,
                prediction_source=f"prediction {pred_name}",
            )
        )

    metrics = compile_metrics(results)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_metrics(metrics=metrics, output_dir=output_dir)
    log_summary(metrics)
    logger.info(f"Wrote {output_dir / 'metrics.json'}")
    return metrics


def list_json_files(folder):
    """The JSON files in `folder` and its subfolders, sorted by path."""
    if not folder.is_dir():
        raise EvaluationError(f"Folder {folder} not found")
    paths = sorted(
        path
        for path in folder.rglob("*.json")
        if path.is_file() and path.name not in NOT_PREDICTIONS
    )
    if not paths:
        raise EvaluationError(f"No JSON files in {folder}")
    return paths


def modality_of_pair(*, gt_name, pred_name):
    """Modality of a local ground-truth/prediction pair, from their file names."""
    gt_modality = modality_from_filename(gt_name)
    pred_modality = modality_from_filename(pred_name)
    if gt_modality and pred_modality and gt_modality != pred_modality:
        raise EvaluationError(
            f"Ground truth {gt_name} ({gt_modality}) is paired with prediction "
            f"{pred_name} ({pred_modality}): files are paired in sorted order, "
            "so both folders must hold the same cases"
        )
    modality = gt_modality or pred_modality
    if modality is None:
        raise EvaluationError(
            f"Cannot tell whether {gt_name} is CTA or MRA: put 'ct' or 'mr' in "
            "its file name as a separate word, as in topcow_ct_001.json"
        )
    return modality


def modality_from_filename(name):
    """CTA or MRA from the words "ct"/"cta" or "mr"/"mra" of a relative path, else None.

    The file name decides: topcow_mr_012.json is MRA. Only if it has neither
    word do the folder names count, the nearest first: ct/case_001.json is CTA.
    Words are separated by _ - . or spaces. A name with both words is an error.
    """
    for part in reversed(PurePosixPath(name).parts):
        words = set(re.split(r"[_\-.\s]+", part.lower()))
        modalities = {MODALITY_WORDS[word] for word in words & MODALITY_WORDS.keys()}
        if len(modalities) > 1:
            raise EvaluationError(
                f"Cannot tell whether {name} is CTA or MRA: {part!r} has both a CTA "
                "and an MRA word"
            )
        if modalities:
            return modalities.pop()
    return None


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------


def case_id_from_filename(name):
    """Case id of an image or JSON file name: without extension and trailing _0000.

    topcow_ct_101_0000.nii.gz -> topcow_ct_101, topcow_ct_101.json -> topcow_ct_101
    """
    name = Path(name).name
    for extension in FILE_EXTENSIONS:
        if name.lower().endswith(extension):
            name = name[: -len(extension)]
            break
    return name.removesuffix(CHANNEL_SUFFIX)


def compile_metrics(results):
    """Content of metrics.json: the case results, sorted by case id, and the aggregates."""
    if not results:
        raise EvaluationError("There are no cases to evaluate")
    results = sorted(results, key=lambda result: result["case_id"])
    repeated = sorted(
        case_id
        for case_id, count in Counter(r["case_id"] for r in results).items()
        if count > 1
    )
    if repeated:
        raise EvaluationError(f"Cases evaluated more than once: {repeated}")

    if is_docker():
        # if in docker environment, hide the "results" field
        # to prevent sensitive info from being leaked
        print("in docker, thus remove `results` key...")
        return {"aggregates": aggregate(results)}

    return {"results": results, "aggregates": aggregate(results)}


def log_summary(metrics):
    aggregates = metrics["aggregates"]
    logger.info(
        f"{aggregates['n_cases']} cases ({aggregates['n_cases_cta']} CTA, "
        f"{aggregates['n_cases_mra']} MRA), "
        f"{aggregates['n_case_vessel_pairs']} case-vessel pairs; "
        f"mean over {aggregates['n_vessels_used']} vessels: "
        f"balanced accuracy {aggregates['balanced_accuracy']:.4f}, "
        f"balanced mean absolute grade error {aggregates['balanced_mae']:.4f}"
    )


def load_json_file(*, location, source=None):
    """Read a JSON file. StenosisFormatError, naming `source` if given, if it is not UTF-8 JSON."""
    with open(location, encoding="utf-8") as f:
        try:
            return json.load(f)
        except ValueError as error:  # not UTF-8, not JSON, or a number Python refuses
            prefix = f"{source}: " if source else ""
            raise StenosisFormatError(
                f"{prefix}{location} is not valid JSON: {error}"
            ) from None


def write_metrics(*, metrics, output_dir):
    # Write a json document used for ranking results on the leaderboard
    write_json_file(location=Path(output_dir) / "metrics.json", content=metrics)


def write_json_file(*, location, content):
    # Writes a json file; allow_nan=False because NaN is not valid JSON
    text = json.dumps(content, indent=4, allow_nan=False)
    # Put the innermost lists, such as the rows of the confusion matrix, on one line.
    # This cannot change a string: JSON strings never contain a raw line break.
    text = re.sub(
        r"\[\n[^\[\]{}]*\n *\]", lambda match: json.dumps(json.loads(match[0])), text
    )
    with open(location, "w", encoding="utf-8") as f:
        f.write(text + "\n")


def cli(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate stenosis predictions locally: pairs the JSON files in "
            "<base_path>/predictions/ and <base_path>/ground-truth/ in sorted "
            "order and writes <base_path>/output/metrics.json."
        )
    )
    parser.add_argument(
        "--base_path",
        type=lambda p: Path(p).absolute(),
        default=Path.cwd(),
        help=(
            "folder with the predictions/ and ground-truth/ subfolders "
            "(default: the current folder)"
        ),
    )
    args = parser.parse_args(argv)

    setup_logger(level=logging.INFO)
    try:
        evaluate_local(args.base_path)
    except (EvaluationError, StenosisFormatError) as error:
        logger.error(str(error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
