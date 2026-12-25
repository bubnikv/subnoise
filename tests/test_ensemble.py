"""subnoise.ensemble: features, the logistic selector, save / load."""
import numpy as np

from subnoise.config import BLANK_INDEX, CHARS
from subnoise.ensemble import N_FEATURES, Selector, char_confidences, features


def test_char_confidences():
    lp = np.full((8, 42), -20.0, np.float32)
    lp[:, BLANK_INDEX] = 0.0
    for f, c in ((1, "O"), (2, "O"), (4, "K"), (6, "K")):
        lp[f, BLANK_INDEX] = -20.0
        lp[f, CHARS.index(c)] = np.log(0.9 if f != 2 else 0.99)
    text, conf = char_confidences(lp)
    assert text == "OKK" and np.allclose(conf, [0.99, 0.9, 0.9])


def test_selector_learns_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    X, y = [], []
    for _ in range(400):
        good_r = rng.random() < 0.5
        rc = rng.uniform(0.8, 1.0, 5) if good_r else rng.uniform(0.3, 0.7, 5)
        cc = rng.uniform(0.3, 0.7, 5) if good_r else rng.uniform(0.8, 1.0, 5)
        X.append(features("OK1ABC 5NN", rc, "OK1ABD 5NN", cc, "OK1ABC 5NN"))
        y.append(0.0 if good_r else 1.0)
    X, y = np.array(X), np.array(y)
    assert X.shape[1] == N_FEATURES
    sel = Selector.fit(X, y)
    assert ((sel.p_second(X) > 0.5) == (y > 0.5)).mean() > 0.95
    sel.save(str(tmp_path / "s.json"))
    sel2 = Selector.load(str(tmp_path / "s.json"))
    assert np.allclose(sel.p_second(X), sel2.p_second(X))
    assert sel2.choose("OK1ABC", [0.99] * 6, "OK1ABD", [0.4] * 6, "OK1ABC") == "OK1ABC"
