import pytest

from scripts.plan_volunteer_holdout import quotas


def test_external_quotas_keep_withheld_fixed_and_redistribute_familiar_shortfall():
    target = dict.fromkeys(range(10), 10)
    capacity = dict.fromkeys(range(10), 15)
    capacity[2] = 5
    result = quotas(target, capacity)
    assert result == {0: 10, 1: 10, 2: 5, 3: 11, 4: 11, 5: 11, 6: 11, 7: 11, 8: 10, 9: 10}


def test_external_quotas_detect_the_two_distinct_capacity_failures():
    target = dict.fromkeys(range(10), 10)
    capacity = dict.fromkeys(range(10), 10)
    with pytest.raises(ValueError, match="withheld strata"):
        quotas(target, capacity | {0: 9})
    with pytest.raises(ValueError, match="familiar pool size"):
        quotas(target, capacity | {2: 9})
