"""Tests for the Study P runner (scripts/stage1/run_study_p.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "stage1"))
import run_study_p as R  # noqa: E402


def test_cluster_bootstrap_with_singleton_clusters_matches_game_bootstrap():
    """If every game is its own cluster, the cluster bootstrap must equal the game bootstrap (same seed)."""
    g = np.random.default_rng(0).normal(0.001, 0.02, 300)
    a = R.ll_gain_ci(g, n_boot=500)
    b = R.ll_gain_ci(g, cluster=np.arange(300), n_boot=500)
    assert abs(a["lo"] - b["lo"]) < 1e-12 and abs(a["hi"] - b["hi"]) < 1e-12


def test_cluster_bootstrap_is_wider_when_clusters_share_a_shock():
    """Games in a cluster that share a common shift give a wider interval than treating them as independent."""
    rng = np.random.default_rng(1)
    shock = np.repeat(rng.normal(0, 0.02, 60), 5)
    g = shock + rng.normal(0, 0.005, 300)
    game = R.ll_gain_ci(g, n_boot=2000)
    clus = R.ll_gain_ci(g, cluster=np.repeat(np.arange(60), 5), n_boot=2000)
    assert clus["hi"] - clus["lo"] > 2 * (game["hi"] - game["lo"])


def test_evaluate_block_finds_a_planted_effect_and_not_a_placebo():
    """Outcomes drawn with a real feature effect on top of the market: the block is detected; a noise column is not."""
    rng = np.random.default_rng(2)
    n = 3000
    df = pd.DataFrame({"season": np.repeat(np.arange(2006, 2024), n // 18 + 1)[:n], "week": 1,
                       "x": rng.normal(size=n), "noise": rng.normal(size=n)})
    m = rng.normal(0, 0.6, n)
    p = 1 / (1 + np.exp(-(m + 0.4 * df.x.to_numpy())))
    y = (rng.random(n) < p).astype(float)
    real = R.evaluate_block(df, ["x"], y, m, with_ci=False)
    fake = R.evaluate_block(df, ["noise"], y, m, with_ci=False)
    assert real["p"] < 0.001 and real["gain"] > 0
    assert fake["p"] > 0.01
