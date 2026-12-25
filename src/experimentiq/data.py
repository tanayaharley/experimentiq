"""Load the Hillstrom email experiment, and generate a synthetic one for demos and tests."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HILLSTROM_PATH = ROOT / "data" / "hillstrom.csv"
HILLSTROM_URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
HILLSTROM_SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"


def _verified(content: bytes) -> bytes:
    """The source has no https, so the checksum is what protects against a changed file."""
    if hashlib.sha256(content).hexdigest() != HILLSTROM_SHA256:
        raise ValueError("hillstrom.csv does not match the expected checksum.")
    return content


def download_hillstrom() -> Path:
    with urllib.request.urlopen(HILLSTROM_URL, timeout=60) as response:  # noqa: S310
        content = _verified(response.read())
    HILLSTROM_PATH.parent.mkdir(exist_ok=True)
    HILLSTROM_PATH.write_bytes(content)
    return HILLSTROM_PATH


def load_hillstrom() -> pd.DataFrame:
    if not HILLSTROM_PATH.exists():
        raise FileNotFoundError("Run `make data` first.")
    _verified(HILLSTROM_PATH.read_bytes())
    return pd.read_csv(HILLSTROM_PATH).rename(columns={"segment": "variant"})


def synthetic_experiment(
    n_per_group: int = 8000, lift: float = 0.10, seed: int = 11
) -> pd.DataFrame:
    """A checkout redesign that raises conversion. Spending habits persist, so CUPED helps."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    habit = rng.gamma(2.0, 1.0, n)
    treated = rng.permutation(np.repeat([False, True], n_per_group))
    before = habit * rng.gamma(4.0, 5.0, n)
    rate = np.clip(0.06 * habit * np.where(treated, 1 + lift, 1.0), 0, 0.95)
    converted = rng.random(n) < rate
    revenue = np.where(converted, rng.gamma(4.0, 12.0, n), 0.0)
    return pd.DataFrame({
        "variant": np.where(treated, "new_checkout", "control"),
        "device": rng.choice(["mobile", "desktop"], n, p=[0.65, 0.35]),
        "spend_before": before.round(2),
        "converted": converted.astype(int),
        "revenue": revenue.round(2),
        "support_contact": (rng.random(n) < 0.03).astype(int),
    })
