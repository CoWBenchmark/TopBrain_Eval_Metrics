from topbrain25_eval.constants import MUL_CLASS_LABEL_MAP, SIDEROAD_COMPONENT_LABELS


def test_MUL_CLASS_LABEL_MAP():
    """
    topbrain
        TB56 =  topbrainv1-common-34 labels + 2 infraICA + ECA + vein
    """
    assert len(MUL_CLASS_LABEL_MAP) == 56 + 1  # and bg

    # topbrain TB56 is consecutive 0 to 56
    assert list(MUL_CLASS_LABEL_MAP.keys()) == [str(x) for x in range(0, 56 + 1)]


def test_SIDEROAD_COMPONENT_LABELS():
    print(f"SIDEROAD_COMPONENT_LABELS = {SIDEROAD_COMPONENT_LABELS}")

    # M1 is highway
    label = "L-M1"
    key = int(next(k for k, v in MUL_CLASS_LABEL_MAP.items() if v == label))
    assert key not in SIDEROAD_COMPONENT_LABELS

    # PICA is sideroad
    label = "L-PICA"
    key = int(next(k for k, v in MUL_CLASS_LABEL_MAP.items() if v == label))
    assert key in SIDEROAD_COMPONENT_LABELS

    # A3 is highway
    label = "R-A3"
    key = int(next(k for k, v in MUL_CLASS_LABEL_MAP.items() if v == label))
    assert key not in SIDEROAD_COMPONENT_LABELS

    # OA is sideroad
    label = "R-OA"
    key = int(next(k for k, v in MUL_CLASS_LABEL_MAP.items() if v == label))
    assert key in SIDEROAD_COMPONENT_LABELS

    # TB56 contains ECA and Vein sideroads
    for key, name in MUL_CLASS_LABEL_MAP.items():
        print(key, name)
        if "MMA" in name or "ICV" in name or "BVR" in name:
            assert int(key) in SIDEROAD_COMPONENT_LABELS
        # the rest ECA or veins are highway
        elif "SSS" in name or "Max" in name:
            assert int(key) not in SIDEROAD_COMPONENT_LABELS
