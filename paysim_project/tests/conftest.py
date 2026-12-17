import pandas as pd
import pytest


@pytest.fixture
def transactions():
    return pd.DataFrame(
        [
            {
                "step": step,
                "type": transaction_type,
                "amount": amount,
                "nameOrig": sender,
                "oldbalanceOrg": old_sender,
                "newbalanceOrig": new_sender,
                "nameDest": receiver,
                "oldbalanceDest": old_receiver,
                "newbalanceDest": new_receiver,
                "isFraud": fraud,
                "isFlaggedFraud": 0,
            }
            for step, transaction_type, amount, sender, receiver, fraud, old_sender, new_sender, old_receiver, new_receiver in [
                (3, "PAYMENT", 50.0, "B", "X", 0, 100.0, 50.0, 0.0, 50.0),
                (1, "TRANSFER", 10.0, "A", "X", 0, 100.0, 90.0, 0.0, 10.0),
                (2, "CASH_OUT", 20.0, "A", "Y", 1, 90.0, 70.0, 0.0, 20.0),
                (4, "TRANSFER", 5.0, "A", "X", 0, 70.0, 65.0, 10.0, 15.0),
            ]
        ]
    )
