from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ctr_pipeline.errors import MissingInputError
from ctr_pipeline.fingerprint import day_fingerprint


def sample_frame(rows: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "id": [f"id-{index}" for index in range(rows)],
            "click": rng.integers(0, 2, rows),
            "ctr": rng.random(rows),
            "site_id": [f"site-{index % 7}" for index in range(rows)],
        }
    )


def write_parts(folder: Path, frame: pd.DataFrame, parts: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for index, positions in enumerate(np.array_split(np.arange(len(frame)), parts)):
        frame.iloc[positions].to_parquet(folder / f"part-{index}.parquet", index=False)


def test_same_rows_in_another_order_and_split_give_same_fingerprint(tmp_path):
    frame = sample_frame()
    shuffled = frame.sample(frac=1, random_state=3).reset_index(drop=True)
    write_parts(tmp_path / "single", frame, parts=1)
    write_parts(tmp_path / "split", shuffled, parts=3)

    assert day_fingerprint(tmp_path / "split") == day_fingerprint(tmp_path / "single")


def test_one_changed_value_changes_fingerprint(tmp_path):
    frame = sample_frame()
    changed = frame.copy()
    changed.loc[5, "ctr"] = changed.loc[5, "ctr"] + 0.25
    write_parts(tmp_path / "before", frame, parts=2)
    write_parts(tmp_path / "after", changed, parts=2)

    assert day_fingerprint(tmp_path / "after") != day_fingerprint(tmp_path / "before")


def test_one_dropped_row_changes_fingerprint(tmp_path):
    frame = sample_frame()
    write_parts(tmp_path / "before", frame, parts=2)
    write_parts(tmp_path / "after", frame.iloc[1:], parts=2)

    assert day_fingerprint(tmp_path / "after") != day_fingerprint(tmp_path / "before")


def test_column_order_does_not_matter(tmp_path):
    frame = sample_frame()
    reordered = frame[list(reversed(frame.columns))]
    write_parts(tmp_path / "original", frame, parts=2)
    write_parts(tmp_path / "reordered", reordered, parts=2)

    assert day_fingerprint(tmp_path / "reordered") == day_fingerprint(tmp_path / "original")


def frame_with_click_value(value) -> pd.DataFrame:
    """The sample frame with a nullable integer click column, where row 0 holds `value`."""
    frame = sample_frame().astype({"click": "Int64"})
    frame.loc[0, "click"] = value
    return frame


def test_nulls_in_an_integer_column_split_any_way_give_same_fingerprint(tmp_path):
    # Only the first of the three parts holds the null row.
    write_parts(tmp_path / "single", frame_with_click_value(pd.NA), parts=1)
    write_parts(tmp_path / "split", frame_with_click_value(pd.NA), parts=3)

    assert day_fingerprint(tmp_path / "split") == day_fingerprint(tmp_path / "single")


def test_null_and_zero_are_different(tmp_path):
    write_parts(tmp_path / "null", frame_with_click_value(pd.NA), parts=1)
    write_parts(tmp_path / "zero", frame_with_click_value(0), parts=1)

    assert day_fingerprint(tmp_path / "zero") != day_fingerprint(tmp_path / "null")


def test_missing_or_empty_folder_raises(tmp_path):
    with pytest.raises(MissingInputError):
        day_fingerprint(tmp_path / "absent")

    empty = tmp_path / "empty"
    write_parts(empty, sample_frame().iloc[:0], parts=1)
    with pytest.raises(MissingInputError):
        day_fingerprint(empty)
