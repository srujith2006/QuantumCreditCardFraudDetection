import pandas as pd
import pytest

from src.data_processing.paysim import chronological_split, validate_paysim_frame


def test_unlabeled_prediction_input_is_valid(transactions):
    unlabeled = transactions.drop(columns=["isFraud", "isFlaggedFraud"])
    validated = validate_paysim_frame(unlabeled, require_target=False)
    assert len(validated) == len(transactions)


def test_invalid_target_is_rejected(transactions):
    transactions.loc[0, "isFraud"] = 2
    with pytest.raises(ValueError, match="isFraud"):
        validate_paysim_frame(transactions)


def test_split_keeps_chronological_periods_disjoint():
    frame = pd.DataFrame({"step": list(range(1, 11))})
    train, validation, test = chronological_split(frame)
    assert frame.loc[train, "step"].max() < frame.loc[validation, "step"].min()
    assert frame.loc[validation, "step"].max() < frame.loc[test, "step"].min()

