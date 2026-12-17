from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data_processing.paysim import validate_paysim_frame

TYPE_VALUES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
HISTORY_FEATURES = [
    "sender_previous_count",
    "sender_previous_mean_amount",
    "sender_previous_max_amount",
    "sender_previous_min_amount",
    "sender_previous_total_amount",
    "sender_frequency_per_step",
    "sender_time_since_previous",
    "sender_amount_deviation",
    "receiver_previous_count",
    "receiver_previous_mean_amount",
    "receiver_previous_total_amount",
    "receiver_frequency_per_step",
    "receiver_time_since_previous",
    "pair_previous_count",
    "pair_time_since_previous",
]
for _transaction_type in TYPE_VALUES:
    HISTORY_FEATURES.append(f"sender_previous_type_{_transaction_type.lower()}_share")
MODEL_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "sender_balance_delta",
    "receiver_balance_delta",
    "amount_to_sender_balance",
    "step_hour",
    *HISTORY_FEATURES,
    "type",
]


@dataclass(frozen=True)
class HistoryConfig:
    window_steps: int | None = None

    def __post_init__(self) -> None:
        if self.window_steps is not None and self.window_steps < 1:
            raise ValueError("window_steps must be positive or None")


@dataclass
class AccountHistory:
    events: deque = field(default_factory=deque)
    minimums: deque = field(default_factory=deque)
    maximums: deque = field(default_factory=deque)
    type_counts: dict = field(default_factory=lambda: defaultdict(int))
    amount_total: float = 0.0
    sequence: int = 0

    def prune(self, current_step: float, window_steps: int | None) -> None:
        if window_steps is None:
            return
        cutoff = current_step - window_steps
        while self.events and self.events[0][0] < cutoff:
            step, amount, kind, event_id = self.events.popleft()
            self.amount_total -= amount
            self.type_counts[kind] -= 1
            if self.minimums and self.minimums[0][0] == event_id:
                self.minimums.popleft()
            if self.maximums and self.maximums[0][0] == event_id:
                self.maximums.popleft()

    def append(self, step: float, amount: float, kind: str) -> None:
        event_id = self.sequence
        self.sequence += 1
        self.events.append((step, amount, kind, event_id))
        self.amount_total += amount
        self.type_counts[kind] += 1
        while self.minimums and self.minimums[-1][1] > amount:
            self.minimums.pop()
        while self.maximums and self.maximums[-1][1] < amount:
            self.maximums.pop()
        self.minimums.append((event_id, amount))
        self.maximums.append((event_id, amount))

    @property
    def count(self) -> int:
        return len(self.events)

    def elapsed(self, current_step: float) -> int:
        return max(0, int(current_step - self.events[-1][0])) if self.events else 0

    def frequency(self, current_step: float) -> float:
        if not self.events:
            return 0.0
        return self.count / max(current_step - self.events[0][0] + 1, 1)

    @property
    def mean(self) -> float:
        return self.amount_total / self.count if self.count else 0.0

    @property
    def minimum(self) -> float:
        return self.minimums[0][1] if self.minimums else 0.0

    @property
    def maximum(self) -> float:
        return self.maximums[0][1] if self.maximums else 0.0


@dataclass
class InteractionHistory:
    steps: deque = field(default_factory=deque)

    def prune(self, current_step: float, window_steps: int | None) -> None:
        if window_steps is None:
            return
        cutoff = current_step - window_steps
        while self.steps and self.steps[0] < cutoff:
            self.steps.popleft()

    def elapsed(self, current_step: float) -> int:
        return max(0, int(current_step - self.steps[-1])) if self.steps else 0


def _cumulative_features(frame: pd.DataFrame, original_index: pd.Index) -> pd.DataFrame:
    ordered = frame.sort_values(["step", "_original_order"], kind="stable").reset_index(drop=True)
    sender_codes, _ = pd.factorize(ordered["nameOrig"], sort=False)
    receiver_codes, _ = pd.factorize(ordered["nameDest"], sort=False)
    pair_keys = sender_codes.astype(np.int64) * (int(receiver_codes.max()) + 1) + receiver_codes
    pair_codes, _ = pd.factorize(pair_keys, sort=False)
    step = ordered["step"].astype("float64")
    amount = ordered["amount"].astype("float64")

    def account_features(group_codes):
        groups = amount.groupby(group_codes, sort=False)
        previous_count = groups.cumcount().astype("float64")
        previous_total = groups.cumsum() - amount
        previous_step = step.groupby(group_codes, sort=False).shift(1)
        first_step = step.groupby(group_codes, sort=False).cummin()
        elapsed = (step - previous_step).fillna(0).clip(lower=0)
        frequency = previous_count / (step - first_step + 1).clip(lower=1)
        return previous_count, previous_total, previous_step, elapsed, frequency

    sender_count, sender_total, sender_last, sender_elapsed, sender_frequency = account_features(sender_codes)
    receiver_count, receiver_total, receiver_last, receiver_elapsed, receiver_frequency = account_features(receiver_codes)
    pair_count, _, pair_last, pair_elapsed, _ = account_features(pair_codes)
    sender_groups = amount.groupby(sender_codes, sort=False)
    sender_running_max = sender_groups.cummax().groupby(sender_codes, sort=False).shift(1).fillna(0)
    sender_running_min = sender_groups.cummin().groupby(sender_codes, sort=False).shift(1).fillna(0)
    sender_mean = sender_total / sender_count.replace(0, np.nan)

    result = pd.DataFrame(
        {
            "step": step,
            "amount": amount,
            "oldbalanceOrg": ordered["oldbalanceOrg"],
            "newbalanceOrig": ordered["newbalanceOrig"],
            "oldbalanceDest": ordered["oldbalanceDest"],
            "newbalanceDest": ordered["newbalanceDest"],
            "sender_balance_delta": ordered["oldbalanceOrg"] - ordered["newbalanceOrig"],
            "receiver_balance_delta": ordered["newbalanceDest"] - ordered["oldbalanceDest"],
            "amount_to_sender_balance": amount / ordered["oldbalanceOrg"].astype("float64").clip(lower=1),
            "step_hour": step % 24,
            "sender_previous_count": sender_count,
            "sender_previous_mean_amount": sender_mean.fillna(0),
            "sender_previous_max_amount": sender_running_max,
            "sender_previous_min_amount": sender_running_min,
            "sender_previous_total_amount": sender_total,
            "sender_frequency_per_step": sender_frequency,
            "sender_time_since_previous": sender_elapsed,
            "sender_amount_deviation": (amount - sender_mean).where(sender_count > 0, 0).fillna(0),
            "receiver_previous_count": receiver_count,
            "receiver_previous_mean_amount": (
                receiver_total / receiver_count.replace(0, np.nan)
            ).fillna(0),
            "receiver_previous_total_amount": receiver_total,
            "receiver_frequency_per_step": receiver_frequency,
            "receiver_time_since_previous": receiver_elapsed,
            "pair_previous_count": pair_count,
            "pair_time_since_previous": pair_elapsed,
            "type": ordered["type"].astype(object),
        }
    )
    for kind in TYPE_VALUES:
        indicator = (ordered["type"] == kind).astype("float64")
        previous_type_count = indicator.groupby(sender_codes, sort=False).cumsum() - indicator
        result[f"sender_previous_type_{kind.lower()}_share"] = (
            previous_type_count / sender_count.replace(0, np.nan)
        ).fillna(0)

    result.index = ordered["_original_order"].to_numpy()
    result = result.sort_index()
    result.index = original_index
    return result.loc[:, MODEL_FEATURES].astype(
        {column: "float32" for column in MODEL_FEATURES if column != "type"}
    )


def build_historical_features(
    transactions: pd.DataFrame,
    config: HistoryConfig | None = None,
    *,
    require_target: bool = False,
) -> pd.DataFrame:
    """Create strictly past-only profiles, processing equal-step rows in stable input order."""
    config = config or HistoryConfig()
    frame = validate_paysim_frame(transactions, require_target=require_target)
    frame = frame.copy()
    frame["_original_order"] = np.arange(len(frame))
    if config.window_steps is None:
        return _cumulative_features(frame, transactions.index)
    ordered = frame.sort_values(["step", "_original_order"], kind="stable")
    senders: dict[str, AccountHistory] = defaultdict(AccountHistory)
    receivers: dict[str, AccountHistory] = defaultdict(AccountHistory)
    pairs: dict[tuple[str, str], InteractionHistory] = defaultdict(InteractionHistory)
    numeric_features = [name for name in MODEL_FEATURES if name != "type"]
    generated_values = np.zeros((len(frame), len(numeric_features)), dtype=np.float32)
    generated_types = np.empty(len(frame), dtype=object)
    columns = [
        "step",
        "amount",
        "nameOrig",
        "nameDest",
        "type",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "_original_order",
    ]
    for row in ordered.loc[:, columns].itertuples(index=False, name=None):
        step, amount = float(row[0]), float(row[1])
        sender, receiver, transaction_type = str(row[2]), str(row[3]), str(row[4])
        sender_history = senders[sender]
        receiver_history = receivers[receiver]
        pair_history = pairs[(sender, receiver)]
        sender_history.prune(step, config.window_steps)
        receiver_history.prune(step, config.window_steps)
        pair_history.prune(step, config.window_steps)
        sender_count, receiver_count = sender_history.count, receiver_history.count
        sender_mean, receiver_mean = sender_history.mean, receiver_history.mean

        features = {
            "step": step,
            "amount": amount,
            "oldbalanceOrg": float(row[5]),
            "newbalanceOrig": float(row[6]),
            "oldbalanceDest": float(row[7]),
            "newbalanceDest": float(row[8]),
            "sender_previous_count": sender_count,
            "sender_previous_mean_amount": sender_mean,
            "sender_previous_max_amount": sender_history.maximum,
            "sender_previous_min_amount": sender_history.minimum,
            "sender_previous_total_amount": sender_history.amount_total,
            "sender_frequency_per_step": sender_history.frequency(step),
            "sender_time_since_previous": sender_history.elapsed(step),
            "sender_amount_deviation": amount - sender_mean if sender_count else 0.0,
            "receiver_previous_count": receiver_count,
            "receiver_previous_mean_amount": receiver_mean,
            "receiver_previous_total_amount": receiver_history.amount_total,
            "receiver_frequency_per_step": receiver_history.frequency(step),
            "receiver_time_since_previous": receiver_history.elapsed(step),
            "pair_previous_count": len(pair_history.steps),
            "pair_time_since_previous": pair_history.elapsed(step),
            "sender_balance_delta": float(row[5] - row[6]),
            "receiver_balance_delta": float(row[8] - row[7]),
            "amount_to_sender_balance": amount / max(float(row[5]), 1.0),
            "step_hour": step % 24,
            "type": transaction_type,
        }
        for kind in TYPE_VALUES:
            features[f"sender_previous_type_{kind.lower()}_share"] = (
                sender_history.type_counts[kind] / sender_count if sender_count else 0.0
            )
        original_order = int(row[9])
        generated_values[original_order] = [features[column] for column in numeric_features]
        generated_types[original_order] = transaction_type

        sender_history.append(step, amount, transaction_type)
        receiver_history.append(step, amount, transaction_type)
        pair_history.steps.append(step)

    result = pd.DataFrame(generated_values, columns=numeric_features, index=transactions.index)
    result["type"] = pd.Series(generated_types, index=transactions.index, dtype="object")
    return result.loc[:, MODEL_FEATURES]


def training_features(transactions: pd.DataFrame, config: HistoryConfig | None = None) -> pd.DataFrame:
    return build_historical_features(transactions, config=config, require_target=True)

