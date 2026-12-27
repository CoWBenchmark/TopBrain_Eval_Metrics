The two cases are from the test cases used in the algorithm submission template repo (https://github.com/CoWBenchmark/TopBrain_Algo_Submission/tree/master/test/expected_output).

The differences between mutated and expected json files are:

- L-A1A2
  - 1st-file: occlusion -> severe (err = 1)
  - 2nd-file: none -> missing (err = 4)
  - BalAcc = 0
  - MAE = (1+4) / 2

- L-M2
  - 1st-file: same (err = 0)
  - 2nd-file: occlusion -> severe (err = 1)
  - BalAcc = 1/2
  - MAE = 1/2

- L-OA
  - 1st-file: missing -> none (err = 4)
  - 2nd-file: none -> severe (err = 2)
  - BalAcc = 0
  - MAE = (2+4)/2

- R-OA
  - 1st-file: none -> moderate (err = 1)
  - 2nd-file: none -> missing (err = 4)
  - BalAcc = 0
  - MAE = (1+4)/2

Overall BalAcc is 20 perfect 1s + the above 4 vessels = 20.5/24 = 0.8541666
Overall MAE is 20 perfect 0s + the above 4 vessels = (2.5+0.5+3+2.5)/24 = 0.3541666

Example `python3 evaluate.py --base_path <test_dir>` local run:

```sh
(.venv) $> python3 evaluate.py --base_path test_evaluations_algo_template_2cases/
[INFO]evaluate: expected_output_dummy_cta.json <-> mutated_output_dummy_cta.json (CTA)
[INFO]evaluate: expected_output_dummy_mra.json <-> mutated_output_dummy_mra.json (MRA)
exec_in_docker? False
[INFO]evaluate: 2 cases (1 CTA, 1 MRA), 41 case-vessel pairs; mean over 24 vessels: balanced accuracy 0.8542, balanced mean absolute grade error 0.3542
...
```
