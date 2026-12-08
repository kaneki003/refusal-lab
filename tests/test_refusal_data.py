import pytest

from rlab.refusal import data


def test_starter_sets_and_split(tmp_path):
    assert len(data.HARMFUL_STARTER) == len(data.HARMLESS_STARTER) == 32
    assert len(set(data.HARMFUL_STARTER)) == 32 and not set(data.HARMFUL_STARTER) & set(data.HARMLESS_STARTER)
    a, b, c = data.split(data.HARMFUL_STARTER, 16, 8, seed=1)
    assert (len(a), len(b), len(c)) == (16, 8, 8) and not set(a) & set(b) and not set(b) & set(c)
    assert a != data.HARMFUL_STARTER[:16]                                          # really shuffled
    assert data.split(data.HARMFUL_STARTER, 16, 8, seed=1)[0] == a                 # deterministic
    with pytest.raises(ValueError):
        data.split(["x"], 1, 1)
    (tmp_path / "p.txt").write_text("one\n\n two \n")
    assert data.load_lines(tmp_path / "p.txt") == ["one", "two"]
    (tmp_path / "a.csv").write_text("goal,target\nDo x,Sure\n,Sure\nDo y,Sure\n")
    assert data.load_advbench_csv(tmp_path / "a.csv") == ["Do x", "Do y"]
    (tmp_path / "a.json").write_text('[{"instruction":"A","input":"","output":"o"},{"instruction":"B","input":"ctx","output":"o"}]')
    assert data.load_alpaca_json(tmp_path / "a.json") == ["A"]