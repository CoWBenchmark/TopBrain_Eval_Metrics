# TopBrain 2026 Stenosis Detection: Evaluation

This is the evaluation method of the [stenosis detection track](https://topbrain2026.grand-challenge.org/stenosis-det-track/).
For each case it compares the algorithm's `head-vessel-stenosis-detection.json` with the ground truth, and it scores
the submission with the two metrics of the [assessment page](https://topbrain2026.grand-challenge.org/assessment/#metrics-for-stenosis-detection):
**balanced accuracy** and **balanced mean absolute grade error**. Both are averaged first over the grades within each
vessel, then over the vessels.

It runs locally without Docker, and as the Grand Challenge evaluation container.

## Method

### One grade per vessel

Each case is scored on its vessels of interest (VOIs):

| Modality | Scored vessels |
| --- | --- |
| CTA | all 24 VOIs: BA, L/R-ICA-C1-C5, L/R-ICA-C6-C7, L/R-M1, L/R-M2, L/R-P1P2, L/R-A1A2, L/R-VA, L/R-OA, VoG, StS, SSS, L/R-TS, L/R-SigS |
| MRA | the 17 arterial VOIs. The 7 venous VOIs (VoG, StS, SSS, L/R-TS, L/R-SigS) do not apply to MRA, so anything a prediction says about them on MRA is ignored |

A stenosis JSON gives each scored vessel one grade on an ordinal scale:

```go
none (0) < moderate (1) < severe (2) < occlusion (3) < vessel missing (4)
```

- A vessel that is not mentioned is `none`.
- A vessel with several entries in `stenoses` gets the worst of their grades. For example, R-P1P2 occlusion + R-P1P2
  moderate → occlusion.
- A vessel listed in `missing` is `missing`, whatever `stenoses` says about it.

The same rules apply to the ground truth and to the prediction. `location`, `d_normal` and `d_stenosis` are not scored.

### Metrics

Both metrics are computed in the same three steps: score each grade of a vessel, average over the grades within each
vessel, then average over the vessels. A vessel is scored over all its cases: every case for an artery, only the CTA
cases for a vein.

**Balanced accuracy** (0 to 1, higher is better):

1. For each vessel, compute the recall of each ground-truth grade: of the cases in which the vessel has this
   ground-truth grade, the fraction in which the algorithm predicted exactly this grade.
2. For each vessel, average the recalls of its grades. This is the balanced accuracy of the vessel.
3. Average the balanced accuracies of all vessels. This is the balanced accuracy of the submission.

**Balanced mean absolute grade error**, or balanced MAE (0 to 4, lower is better):

1. For each vessel, compute the mean absolute grade error of each ground-truth grade: over the cases in which the
   vessel has this ground-truth grade, the average of |predicted grade − ground-truth grade|. For example, predicting
   `severe` (2) for a vessel that is `none` (0) is an error of 2.
2. For each vessel, average these errors over its grades. This is the balanced MAE of the vessel.
3. Average the balanced MAEs of all vessels. This is the balanced MAE of the submission.

A grade that never occurs in a vessel's ground truth has neither a recall nor an error there, so it is left out of
step 2 for this vessel. This is what scikit-learn's `balanced_accuracy_score` does; the test suite checks the two
against each other for every vessel.

The same in formulas, with these symbols:

- $n^v_{g,p}$ is the number of cases in which vessel $v$ has ground-truth grade $g$ and predicted grade $p$;
- $n^v_g = \sum_p n^v_{g,p}$ is the number of cases in which vessel $v$ has ground-truth grade $g$;
- $G_v$ is the set of grades that occur in the ground truth of vessel $v$;
- $V$ is the set of vessels with at least one case: all 24, or the 17 arteries if there are only MRA cases.

$$
\text{balanced accuracy} = \frac{1}{|V|} \sum_{v \in V} \frac{1}{|G_v|} \sum_{g \in G_v} \frac{n^v_{g,g}}{n^v_g}
$$

$$
\text{balanced MAE} = \frac{1}{|V|} \sum_{v \in V} \frac{1}{|G_v|} \sum_{g \in G_v} \frac{1}{n^v_g} \sum_{p=0}^{4} n^v_{g,p} \, |p - g|
$$

Read from right to left, each formula is steps 1, 2 and 3.

### Example

These are the results for the four synthetic cases in [test_evaluations/](test_evaluations/): 2 CTA and 2 MRA, so 4
cases per artery and 2 per vein.

**Steps 1 and 2, for one vessel.** The four cases of BA, grouped by ground-truth grade:

| Ground-truth grade of BA | Predicted grade | Recall | Mean absolute grade error |
| --- | --- | ---: | ---: |
| none (0) in 2 cases | none (0) in both cases | 2/2 = 1 | (0 + 0) / 2 = 0 |
| moderate (1) in 1 case | moderate (1) | 1/1 = 1 | 0 / 1 = 0 |
| severe (2) in 1 case | moderate (1) | 0/1 = 0 | 1 / 1 = 1 |
| **Average over the 3 grades** | | **(1 + 1 + 0) / 3 = 2/3** | **(0 + 0 + 1) / 3 = 1/3** |

**Step 3, over all vessels.** 17 of the 24 vessels are graded correctly in every case. Each of them has a balanced
accuracy of 1 and a balanced MAE of 0. The other 7:

| Vessel | Ground truth → prediction | Balanced accuracy of the vessel | Balanced MAE of the vessel |
| --- | --- | ---: | ---: |
| BA | none → none (2 cases)<br>moderate → moderate (1 case)<br>severe → moderate (1 case) | (1 + 1 + 0) / 3 = 2/3 | (0 + 0 + 1) / 3 = 1/3 |
| R-P1P2 | none → none (3 cases)<br>occlusion → severe (1 case) | (1 + 0) / 2 = 1/2 | (0 + 1) / 2 = 1/2 |
| R-M2 | none → none (3 cases)<br>moderate → occlusion (1 case) | (1 + 0) / 2 = 1/2 | (0 + 2) / 2 = 1 |
| R-VA | none → none (3 cases)<br>none → severe (1 case) | 3/4 | 2/4 = 1/2 |
| R-OA | none → none (2 cases)<br>none → missing (1 case)<br>missing → none (1 case) | (2/3 + 0) / 2 = 1/3 | (4/3 + 4) / 2 = 8/3 |
| VoG | none → none (1 case)<br>none → occlusion (1 case) | 1/2 | 3/2 |
| L-TS | none → none (1 case)<br>none → moderate (1 case) | 1/2 | 1/2 |

- Balanced accuracy of the submission = (17 × 1 + 2/3 + 1/2 + 1/2 + 3/4 + 1/3 + 1/2 + 1/2) / 24 = 83/96 ≈ 0.8646
- Balanced MAE of the submission = (17 × 0 + 1/3 + 1/2 + 1 + 1/2 + 8/3 + 3/2 + 1/2) / 24 = 7/24 ≈ 0.2917

### Format checks

A prediction that cannot be scored as intended fails the evaluation, with a message naming the case and the value.
It is not scored as if the entry were absent. This happens when:

- the file is not valid JSON in UTF-8, or not a JSON object;
- it has a top-level key other than `stenoses` and `missing` (a misspelled `"stenosis"` would otherwise silently
  count as no findings);
- `stenoses` or `missing` is not a list, or an entry of `stenoses` is not an object;
- an entry of `stenoses` has no `vessel` or no `grade`;
- a vessel is not one of the 24 VOI names, spelled exactly as above (`L-ICA-C1-C5`, not `l-ica-c1-c5`);
- a grade is not exactly `moderate`, `severe` or `occlusion`.

Further notes:

- A file without `stenoses` or `missing` counts as having an empty list.
- Venous VOIs are valid names on MRA; they are just not scored there.
- **Other keys of a stenosis entry (`location`, `d_normal`, `d_stenosis`, anything else) are ignored.**

The ground-truth files are checked the same way.

## `metrics.json`

```jsonc
{
    "results": [                      // one entry per case, sorted by case id
        {
            "case_id": "synthetic_ct_001",
            "gt_filename": "synthetic_ct_001.json",
            "modality": "CTA",            // CTA or MRA
            "n_vessels": 24,              // vessels scored: 24 for CTA, 17 for MRA
            "n_correct": 22,              // vessels with the right grade
            "grades": {                   // ground-truth and predicted grade of every scored vessel
                "BA": {"gt": "moderate", "pred": "moderate"},
                "R-P1P2": {"gt": "occlusion", "pred": "severe"},
                ...
            }
        },
        ...
    ],
    "aggregates": {
        "balanced_accuracy": 0.8646,      // mean over the vessels
        "balanced_mae": 0.2917,           // mean over the vessels
        "n_vessels_used": 24,             // vessels with at least one case
        "n_cases": 4,
        "n_cases_cta": 2,
        "n_cases_mra": 2,
        "n_case_vessel_pairs": 82,        // (case, vessel) pairs over all cases: 24 per CTA case, 17 per MRA case
        "per_vessel": {                   // always all 24 vessels
            "BA": {
                "n_cases": 4,             // cases in which the vessel is scored; veins: CTA cases only
                "n_grades_used": 3,       // grades that occur in this vessel's ground truth
                "balanced_accuracy": 0.6667,
                "balanced_mae": 0.3333,
                "rows_gt_cols_pred": [    // grades in the order of confusion_matrix.labels
                    [2, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0],
                    [0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0]
                ]
            },
            ...
        },
        "confusion_matrix": {             // all vessels together, as an overview: no score is computed from it
            "labels": ["none", "moderate", "severe", "occlusion", "missing"],
            "rows_gt_cols_pred": [
                [68, 1, 1, 1, 1],
                [0, 2, 0, 1, 0],
                [0, 1, 1, 0, 0],
                [0, 0, 1, 1, 0],
                [1, 0, 0, 0, 2]
            ]
        }
    }
}
```

The aggregates can be recomputed from `results` alone. The file never contains `NaN`: undefined values are `null`,
such as the scores of the veins when there are only MRA cases.

## Usage locally, without Docker

With Python 3.10 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 evaluate.py --base_path <folder>
```

`<folder>` holds two subfolders:

```sh
<folder>/
├── ground-truth/      topcow_ct_001.json, topcow_mr_012.json, ...
└── predictions/       one prediction JSON per case
```

- The JSON files of the two folders are paired in sorted path order, so both folders must hold the same cases.
  Giving the files the same names is the simplest way to ensure this. The evaluation fails if a prediction is paired
  with one ground-truth file but has the name of another, as happens when the same names sit in differently named
  subfolders.
- **NOTE: The file names give the modality: `ct` or `mr` (or `cta` / `mra`)** must be a separate word of the name, separated
  by `_`, `-` or `.`, as in `topcow_ct_001.json`. If the file name has neither, the nearest folder name with one
  counts, as in `ct/001.json`. A name with both, or a CTA file paired with an MRA file, is an error.
- The case id is the ground-truth file name without `.json`.
- The results are written to `<folder>/output/metrics.json`. A `metrics.json` from an earlier run is deleted first,
  so a failed run leaves none.
- Without `--base_path`, the current folder is used.

To only check that JSON files follow the format:

```sh
python3 stenosis_metrics.py my_output/*.json
```

## Testing

```sh
pip install -r requirements-dev.txt
python3 -m pytest
```

Run this from this folder, in the virtual environment from [Usage locally, without Docker](#usage-locally-without-docker).

The tests are in [test_evaluations/](test_evaluations/):

| Path | Contents |
| --- | --- |
| `test_stenosis_metrics.py` | Unit tests of the metric with hand-computed values: grade rules, format checks, MRA vessels, balanced metrics per vessel and their means, grades and vessels that do not occur, a cross-check with scikit-learn |
| `test_evaluate.py` | End-to-end tests: local mode, Grand Challenge mode without Docker, the `/invoke` endpoint, error cases, file names, `compare_docker_metrics.py` |
| `ground-truth/`, `predictions/` | Four synthetic cases (2 CTA, 2 MRA) covering every grade, several stenoses on one vessel, a vessel both stenosed and missing, false positives, and venous findings on MRA |
| `docker-input/` | The same predictions as Grand Challenge provides them: `predictions.json` and one folder per job (random job ids, shuffled order) |
| `output/expected_metrics.json` | The `metrics.json` that the local mode, the Grand Challenge mode and the Docker container must all write |
