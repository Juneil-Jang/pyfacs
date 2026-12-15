import numpy as np
import pandas as pd
import pytest

from pyfacs.preservation import marker_preservation, batch_by_group


def test_known_biology_and_batch_shift():
    rng = np.random.default_rng(13)
    d = np.repeat(np.arange(16), 80)
    batch = d % 2
    group = d // 2 % 2
    obs = pd.DataFrame(dict(DonorID=d.astype(str), SampleID=d.astype(str), Group=group.astype(str),
                            Batch=batch.astype(str), Reference=False, ClusterID="0"))
    data = pd.DataFrame({"effect": group * 4 + batch * 2 + rng.normal(size=len(d)) * .05,
                         "neutral": rng.normal(size=len(d))})
    corrected = data.copy()
    corrected["effect"] -= 2 * batch
    summary = marker_preservation(data, corrected, obs)["marker_qc"]
    fixed = summary.query("Population == 'All'").set_index("Marker")
    assert fixed.loc["effect","AdjustedBefore"] == pytest.approx(4, abs=.04)
    assert fixed.loc["effect","AdjustedAfter"] == pytest.approx(4, abs=.04)
    assert fixed.loc["effect","EMDPost"] < fixed.loc["effect","EMDPre"]
    assert fixed.loc["neutral","MeanAbsShift"] == 0
    lost = corrected.copy()
    lost["effect"] -= 4 * group
    loss = marker_preservation(data, lost, obs)["marker_qc"]
    assert abs(loss.query("Marker=='effect'").AdjustedAfter.iloc[0]) < .04
    qc = batch_by_group(data.values, corrected.values, obs)
    assert set(qc.Group) == {"All", "0", "1"}
    assert qc.query("Group=='0'").Post.item() < qc.query("Group=='0'").Pre.item()
