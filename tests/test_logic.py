"""
Logic tests that run WITHOUT a GPU, model weights, or ultralytics.

They exercise the tracker, line counter, and analytics on synthetic detections,
so you can verify the counting logic is correct before wiring up the model.

Run:  python tests/test_logic.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peoplecount.detector import Detection
from peoplecount.tracker import CentroidTracker
from peoplecount.counter import LineCounter
from peoplecount.analytics import SessionAnalytics


def _box(cx, cy, w=40, h=80, conf=0.9):
    return Detection(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, conf)


def test_tracker_keeps_stable_id():
    tr = CentroidTracker(max_missed=5, max_distance=100)
    for x in range(100, 400, 20):
        tracks = tr.update([_box(x, 200)])
    assert len(tracks) == 1, f"expected 1 track, got {len(tracks)}"
    assert tr.total_ids_created == 1, "a single moving person must keep one ID"
    print("PASS: tracker keeps a stable ID for one moving person")


def test_tracker_two_people():
    tr = CentroidTracker(max_distance=100)
    for x in range(100, 300, 20):
        tracks = tr.update([_box(x, 150), _box(x, 400)])
    assert len(tracks) == 2, f"expected 2 tracks, got {len(tracks)}"
    assert tr.total_ids_created == 2
    print("PASS: tracker separates two people")


def test_line_counter_in_and_out():
    # Vertical line at x=250, from (250,0) to (250,480).
    counter = LineCounter(a=(250, 0), b=(250, 480))
    tr = CentroidTracker(max_distance=200)

    # Person A walks left->right (crossing x=250 once).
    for x in range(150, 360, 20):
        counter.update(tr.update([_box(x, 240)]))
    assert counter.count_in + counter.count_out == 1, "one crossing expected"
    one_dir = (counter.count_in, counter.count_out)

    # Person B walks right->left on a separate row.
    tr2 = CentroidTracker(max_distance=200)
    counter2 = LineCounter(a=(250, 0), b=(250, 480))
    for x in range(360, 140, -20):
        counter2.update(tr2.update([_box(x, 240)]))
    other_dir = (counter2.count_in, counter2.count_out)

    # The two opposite walks must be counted in opposite directions.
    assert one_dir != other_dir, "opposite directions must differ"
    assert sum(other_dir) == 1
    print(f"PASS: line counter registers direction (L->R={one_dir}, R->L={other_dir})")


def test_line_counter_no_false_positive():
    # Person stays entirely on one side; must never count.
    counter = LineCounter(a=(250, 0), b=(250, 480))
    tr = CentroidTracker(max_distance=200)
    for x in range(60, 200, 20):
        counter.update(tr.update([_box(x, 240)]))
    assert counter.count_in == 0 and counter.count_out == 0, "no crossing => no count"
    print("PASS: line counter does not miscount people who never cross")


def test_analytics_summary_and_export(tmp_path=Path("/tmp/pc_test")):
    tmp_path.mkdir(parents=True, exist_ok=True)
    a = SessionAnalytics(source="synthetic")
    a.record(0, present=2, entered=0, exited=0, occupancy=2, track_ids=[1, 2])
    a.record(1, present=3, entered=1, exited=0, occupancy=3, track_ids=[1, 2, 3])
    a.record(2, present=1, entered=1, exited=1, occupancy=0, track_ids=[3])
    s = a.summary(fps=10)
    assert s["frames"] == 3
    assert s["peak_present"] == 3
    assert s["total_entered"] == 1
    assert s["unique_people_seen"] == 3
    csv_path = a.to_csv(tmp_path / "out.csv")
    json_path = a.to_json(tmp_path / "out.json", fps=10)
    assert csv_path.exists() and json_path.exists()
    assert "present" in csv_path.read_text()
    print("PASS: analytics summary + CSV/JSON export")


def main():
    tests = [
        test_tracker_keeps_stable_id,
        test_tracker_two_people,
        test_line_counter_in_and_out,
        test_line_counter_no_false_positive,
        test_analytics_summary_and_export,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            failed += 1
            print(f"FAIL: {t.__name__}: {e}")
        except Exception as e:  # noqa
            failed += 1
            print(f"ERROR: {t.__name__}: {e!r}")
    print("-" * 50)
    print("ALL TESTS PASSED" if failed == 0 else f"{failed} TEST(S) FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
