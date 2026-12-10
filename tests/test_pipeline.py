import pandas as pd
import pytest

from src.data_loader import load_dataset
from src.train import make_pipeline, build_models


def _write_uci(tmp_path, rows):
    path = tmp_path / "SMSSpamCollection"
    path.write_text("\n".join(f"{l}\t{m}" for l, m in rows), encoding="utf-8")
    return path


def test_loader_drops_duplicates_and_conflicts(tmp_path):
    path = _write_uci(tmp_path, [
        ("ham", "see you at 5"),
        ("ham", "see you at 5"),          # exact duplicate -> keep one
        ("spam", "WIN a prize now"),
        ("ham", "WIN a prize now"),       # conflicting label -> drop both
    ])
    df = load_dataset(path)
    assert df["message"].tolist() == ["see you at 5"]


def test_loader_rejects_unknown_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_dataset(path)


@pytest.mark.parametrize("name", list(build_models()))
def test_pipeline_fits_and_predicts_raw_text(name):
    X = ["win £1000 now!!!", "free entry call now", "ok see you later",
         "are you coming home", "claim your prize £500", "lunch at noon?"] * 3
    y = [1, 1, 0, 0, 1, 0] * 3
    model = make_pipeline(build_models()[name]).fit(X, y)
    pred = model.predict(["WIN £1000 NOW!!!", "see you at lunch"])
    assert list(pred) == [1, 0]
