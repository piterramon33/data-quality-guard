from datetime import timedelta

import numpy as np
import pytest

from dqguard import guard, samples
from dqguard.batch import Batch
from dqguard.errors import DEV_ERRORS


@pytest.fixture(scope="module")
def profile():
    return guard.learn(samples.history(seed=1))


@pytest.fixture(scope="module")
def fresh():
    # clean days the profile never saw
    return samples.make_batches(samples.EPOCH + timedelta(days=56), 14, seed=99)


def test_profile_learns_types_and_roles(profile):
    col = profile["column"]
    assert col["order_id"]["key"] is True
    assert "key" not in col["customer_id"]
    assert col["order_date"]["kind"] == "date"
    assert col["quantity"]["kind"] == "int"
    assert col["amount"]["kind"] == "float"
    assert set(col["channel"]["categories"]["freq"]) == {"web", "app", "store"}
    assert "a.a@a.a" in col["email"]["shapes"]["known"]
    assert col["amount"]["shift"]["log"] is True


def test_clean_batches_rarely_block(profile, fresh):
    blocked = sum(guard.check(b, profile).verdict == "block" for b in fresh)
    assert blocked <= 2


@pytest.mark.parametrize("name", list(DEV_ERRORS))
def test_strong_errors_block_for_the_right_reason(profile, fresh, name):
    func, levels, targets = DEV_ERRORS[name]
    rng = np.random.default_rng(0)
    for batch in fresh[:3]:
        report = guard.check(func(batch, rng, levels[-1]), profile)
        assert report.verdict == "block"
        assert any(a.level == "block" and a.column in targets for a in report.alerts)


def test_missing_column_blocks(profile, fresh):
    batch = fresh[0].copy()
    del batch.columns["amount"]
    report = guard.check(batch, profile)
    assert report.verdict == "block"
    assert report.alerts[0].check == "missing_column"


def test_disabling_a_check_removes_its_alert(profile, fresh):
    damaged = DEV_ERRORS["type_break"][0](fresh[0], np.random.default_rng(0), 0.3)
    on = guard.check(damaged, profile)
    off = guard.check(damaged, profile, disabled={"parse"})
    assert any(a.check == "parse" for a in on.alerts)
    assert not any(a.check == "parse" for a in off.alerts)


def test_unit_change_message_gives_the_real_ratio(profile, fresh):
    damaged = DEV_ERRORS["unit_change"][0](fresh[0], np.random.default_rng(0), 100.0)
    shift = next(a for a in guard.check(damaged, profile).alerts if a.check == "shift")
    ratio = float(shift.message.split("(")[1].split("x")[0])
    assert 80 < ratio < 120


def test_csv_round_trip(tmp_path, fresh):
    path = tmp_path / f"orders_{fresh[0].day.isoformat()}.csv"
    fresh[0].to_csv(path)
    back = Batch.from_csv(path)
    assert back.day == fresh[0].day
    assert back.columns == fresh[0].columns


def test_learn_needs_two_weeks():
    with pytest.raises(ValueError):
        guard.learn(samples.history(seed=1)[:7])


def test_shape():
    assert guard.shape("juan.perez12@gmail.com") == "a.a9@a.a"
    assert guard.shape("ORD-01000001") == "a-9"


def test_fresh_errors_run_and_the_expected_misses_stay_documented(profile, fresh):
    from dqguard.fresh_errors import FRESH_ERRORS

    rng = np.random.default_rng(1)
    for name, (func, levels, targets) in FRESH_ERRORS.items():
        report = guard.check(func(fresh[0], rng, levels[-1]), profile)
        right = any(a.level == "block" and a.column in targets for a in report.alerts)
        if name in ("near_duplicates", "inconsistent_total"):
            assert not right, name  # blind spots named in the README
        else:
            assert right, name
