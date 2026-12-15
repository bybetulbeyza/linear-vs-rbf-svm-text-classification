import pytest
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier

from src.svm_experiment import build_pipeline


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_pipeline_strategy(kernel):
    ovr = build_pipeline(kernel, "ovr").named_steps["clf"]
    ovo = build_pipeline(kernel, "ovo").named_steps["clf"]
    assert isinstance(ovr, OneVsRestClassifier)
    assert isinstance(ovo, OneVsOneClassifier)
    assert ovr.estimator.kernel == kernel
    assert ovo.estimator.kernel == kernel
