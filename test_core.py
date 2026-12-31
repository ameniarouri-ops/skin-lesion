import pytest
from core import split_by_group,sens_spec

def test_groups_do_not_leak():
    rows=[(i,i%2,i//3) for i in range(300)]
    parts=split_by_group(rows); groups=[{r[2] for r in p} for p in parts]
    assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    assert sum(map(len,parts))==300

def test_metrics():
    assert sens_spec([1,1,0,0],[0.9,0.1,0.2,0.8])==(0.5,0.5)

def test_bad_split_rejected():
    with pytest.raises(ValueError): split_by_group([(1,0,1),(2,1,2)],val=0.5,test=0.5)

def test_metric_input_validation():
    with pytest.raises(ValueError): sens_spec([1],[0.2,0.3])
