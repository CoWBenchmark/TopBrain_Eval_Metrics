import json
from pathlib import Path

from topbrain25_eval.constants import GT_NEIGHBOR_JSON_FILENAME, MUL_CLASS_LABEL_MAP

# Get the current script directory
script_dir = Path(__file__).parent
print(f"script_dir = {script_dir}")


def test_valid_neighbors_tb56_json():
    gt_neighbor_json_path = script_dir / GT_NEIGHBOR_JSON_FILENAME

    # read the gt neighbor dict
    with open(gt_neighbor_json_path) as f:
        gt_neighbors_dict = json.load(f)

    # TB56 keys are 1 to 56
    total_count = len(MUL_CLASS_LABEL_MAP)
    assert list(gt_neighbors_dict.keys()) == [str(x) for x in range(1, total_count)]

    neighbors = []
    for k, v in gt_neighbors_dict.items():
        for node in v:
            neighbors.append((int(k), node))
    print(neighbors)

    # neighbor pairs are symmetric
    for n_pair in neighbors:
        # print(n_pair)
        (n1, n2) = n_pair
        # print((n2, n1))
        assert (n2, n1) in neighbors, f"{n1}, {n2} exists, but no {n2}, {n1}"

    # even number of pairs
    assert len(neighbors) % 2 == 0

    # test left-right symmetry of the neighbors
    for key, name in MUL_CLASS_LABEL_MAP.items():
        print(key, name)

        if name.startswith(("L-", "R-")):
            other_side = "R-" if name.startswith("L-") else "L-"
            other_name = other_side + name[2:]
            other_key = next(
                k for k, v in MUL_CLASS_LABEL_MAP.items() if v == other_name
            )
            a = len(gt_neighbors_dict[key])
            b = len(gt_neighbors_dict[other_key])
            print(f"name, key, a = {name, key, a}")
            print(f"other_name, other_key, b = {other_name, other_key, b}")

            assert a == b, f"{a, b} not symmetrical!"
