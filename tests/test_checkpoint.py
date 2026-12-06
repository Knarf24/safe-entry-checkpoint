"""Offline tests for checkpoint.py (the door decision) and door.py (count and log).
Run: python tests/test_checkpoint.py  (or python -m pytest tests)"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import checkpoint  # noqa: E402
import door  # noqa: E402
from checkpoint import Face, decide  # noqa: E402

MASK = Face((10, 10, 60, 60), 0.9, 0.97)
NO_MASK = Face((90, 10, 60, 60), 0.9, 0.08)


# ---- the decision ------------------------------------------------------------------
def test_nobody_at_the_door():
    d = decide([], 0, 10, True)
    assert not d.allowed and d.headline == "No one detected"


def test_masked_people_with_room_come_in():
    d = decide([MASK, MASK], inside=3, capacity=10, mask_required=True)
    assert d.allowed and d.headline == "Welcome: 2 people may enter"
    assert d.speech == "Thank you for wearing a mask. Welcome in. 5 spaces left."
    d = decide([MASK], inside=8, capacity=10, mask_required=True)
    assert d.speech.endswith("1 space left.")


def test_missing_mask_is_stopped_only_when_masks_are_required():
    d = decide([NO_MASK], 0, 10, True)
    assert not d.allowed and d.headline == "Mask needed: 1 of 1 without a mask"
    assert d.speech == "Sorry, you must wear a mask before entering."
    d = decide([MASK, NO_MASK, NO_MASK], 0, 10, True)
    assert d.speech == "Sorry, 2 of you must wear a mask before entering."
    d = decide([NO_MASK], 0, 10, False)
    assert d.allowed and d.speech == "Welcome in. 9 spaces left."


def test_capacity():
    d = decide([MASK], inside=10, capacity=10, mask_required=True)
    assert not d.allowed and d.speech == "Sorry, we are full right now. Please wait a moment."
    d = decide([MASK, MASK, MASK], inside=8, capacity=10, mask_required=True)
    assert not d.allowed and d.headline == "Over capacity: 3 people, 2 space left"
    assert d.speech == "Sorry, only 2 more people can enter right now."
    d = decide([MASK, MASK], inside=12, capacity=10, mask_required=True)  # over-full never goes negative
    assert d.headline == "Over capacity: 2 people, 0 space left"


def test_mask_threshold():
    assert Face((0, 0, 1, 1), 1, 0.5).masked and not Face((0, 0, 1, 1), 1, 0.49).masked


# ---- the door: count and log ------------------------------------------------------
class FakeChecker:
    def __init__(self):
        self.faces = []

    def analyse(self, rgb):
        return list(self.faces)


def photo(w=200, h=120):
    return bytes(w * h * 4), w, h


def run(faces, capacity=10, mask_required=True):
    door.checker.faces = faces
    pixels, result = door.check(*photo(), capacity, mask_required, False)
    assert len(pixels) == 200 * 120 * 4
    return json.loads(result)


def test_count_goes_up_only_when_allowed_and_down_when_someone_leaves():
    door.checker = FakeChecker()
    door.reset()
    r = run([MASK, MASK])
    assert r["allowed"] and r["inside"] == 2 and r["masked"] == 2
    r = run([NO_MASK])
    assert not r["allowed"] and r["inside"] == 2
    assert door.someone_left() == 1
    assert door.someone_left() == 0 and door.someone_left() == 0  # never below zero


def test_entry_log_newest_first_and_capped_at_50():
    door.checker = FakeChecker()
    door.reset()
    r = run([MASK, NO_MASK])
    assert r["log"][0]["result"] == "Stopped" and r["log"][0]["masks"] == "1/2"
    for _ in range(60):
        r = run([], capacity=10)
    assert len(r["log"]) == 50 and len(door.log) == 61
    assert r["log"][0]["people"] == 0
    door.reset()
    assert door.log == [] and door.inside == 0


def test_faces_are_reported_with_mask_chance():
    door.checker = FakeChecker()
    door.reset()
    r = run([MASK, NO_MASK])
    assert r["faces"] == [{"box": [10, 10, 60, 60], "mask": 0.97}, {"box": [90, 10, 60, 60], "mask": 0.08}]


# ---- the real models -------------------------------------------------------------
def test_real_models_load_and_score_a_crop():
    checker = checkpoint.MaskChecker()
    blank = np.full((240, 320, 3), 128, np.uint8)
    assert checker.analyse(blank) == []
    p = checker.mask_probability(blank, (100, 60, 80, 80))
    assert 0.0 <= p <= 1.0
    assert checker.mask_probability(blank, (500, 500, 10, 10)) == 0.0  # box outside the photo


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
