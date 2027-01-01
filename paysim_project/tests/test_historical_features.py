from src.feature_engineering.historical import HistoryConfig, MODEL_FEATURES, build_historical_features


def test_profiles_only_include_prior_rows_in_chronological_order(transactions):
    features = build_historical_features(transactions)

    assert features.loc[1, "sender_previous_count"] == 0
    assert features.loc[2, "sender_previous_count"] == 1
    assert features.loc[0, "sender_previous_count"] == 0
    assert features.loc[3, "sender_previous_count"] == 2
    assert features.loc[3, "pair_previous_count"] == 1
    assert features.loc[3, "receiver_previous_count"] == 2


def test_labels_and_future_transaction_values_do_not_change_past_features(transactions):
    original = build_historical_features(transactions)
    changed = transactions.copy()
    changed.loc[3, "isFraud"] = 1
    changed.loc[3, "amount"] = 99999
    changed.loc[3, "newbalanceDest"] = 99999
    after_change = build_historical_features(changed)

    assert original.iloc[1].equals(after_change.iloc[1])
    assert original.iloc[2].equals(after_change.iloc[2])
    assert "nameOrig" not in MODEL_FEATURES
    assert "nameDest" not in MODEL_FEATURES
    assert "isFraud" not in MODEL_FEATURES
    assert "isFlaggedFraud" not in MODEL_FEATURES


def test_history_window_excludes_expired_rows(transactions):
    features = build_historical_features(transactions, HistoryConfig(window_steps=2))
    assert features.loc[3, "sender_previous_count"] == 1


def test_vectorized_full_history_matches_large_window(transactions):
    unbounded = build_historical_features(transactions)
    windowed = build_historical_features(transactions, HistoryConfig(window_steps=100))
    for column in MODEL_FEATURES:
        assert unbounded[column].tolist() == windowed[column].tolist()

