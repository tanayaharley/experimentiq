"""The published numbers must match a fresh run. Skipped where the data has not been downloaded."""

import json

import pytest

from experimentiq import data, hillstrom


def test_changed_download_is_rejected():
    with pytest.raises(ValueError, match="checksum"):
        data._verified(b"tampered")


@pytest.mark.skipif(not data.HILLSTROM_PATH.exists(), reason="run `make data`")
def test_saved_results_and_memo_are_current():
    fresh = json.loads(json.dumps(hillstrom.run()))
    saved = json.loads((data.ROOT / "results" / "hillstrom.json").read_text())
    for new, old in zip(fresh["analysis"]["arms"], saved["analysis"]["arms"], strict=True):
        assert new["decision"] == old["decision"]
        for a, b in zip(new["metrics"], old["metrics"], strict=True):
            assert a["effect"]["difference"] == pytest.approx(b["effect"]["difference"])
    memo = (data.ROOT / "docs" / "decision_memo.md").read_text()
    assert memo == hillstrom.write_memo(saved)
