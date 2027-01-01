from __future__ import annotations

import json
import time
from pathlib import Path
from typing import cast

import joblib
import numpy as np
import pennylane as qml
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

N_QUBITS = 4
N_LAYERS = 2
SEED = 42


def _device():
    return qml.device("default.qubit", wires=N_QUBITS, shots=None)


def _embedding_circuit(features, weights, architecture: str):
    qml.AngleEmbedding(features, wires=range(N_QUBITS), rotation="Y")
    if architecture == "vqc":
        qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    else:
        for layer in range(N_LAYERS):
            for wire in range(N_QUBITS):
                qml.RY(weights[layer, wire, 0], wires=wire)
                qml.RZ(weights[layer, wire, 1], wires=wire)
            for wire in range(N_QUBITS):
                qml.CNOT(wires=[wire, (wire + 1) % N_QUBITS])
            qml.AngleEmbedding(features, wires=range(N_QUBITS), rotation="Z")
    return [qml.expval(qml.PauliZ(wire)) for wire in range(N_QUBITS)]


def _quantum_node(architecture: str):
    return qml.QNode(
        lambda features, weights: _embedding_circuit(features, weights, architecture),
        _device(),
        interface="autograd",
        diff_method="parameter-shift",
    )


def _weight_shape(architecture: str):
    return qml.StronglyEntanglingLayers.shape(n_layers=N_LAYERS, n_wires=N_QUBITS) if architecture == "vqc" else (
        N_LAYERS,
        N_QUBITS,
        2,
    )


def _logit(qnode, features, weights, readout):
    measurements = qnode(features, weights)
    return qml.math.dot(qml.math.stack(measurements), readout)  # type: ignore[attr-defined]


def _probability(qnode, features, weights, readout):
    return 1.0 / (1.0 + qml.math.exp(-_logit(qnode, features, weights, readout)))  # type: ignore[operator]


def _predict_probabilities(qnode, values, weights, readout):
    return np.asarray(
        [_probability(qnode, row, weights, readout) for row in values],
        dtype=float,
    )


def train_variational_model(values, labels, architecture: str, *, epochs: int = 8, seed: int = SEED):
    if architecture not in {"vqc", "qnn"}:
        raise ValueError("architecture must be 'vqc' or 'qnn'")
    rng = np.random.default_rng(seed)
    weights = qml.numpy.array(rng.normal(0, 0.15, _weight_shape(architecture)), requires_grad=True)
    readout = qml.numpy.array(rng.normal(0, 0.2, N_QUBITS), requires_grad=True)
    qnode = _quantum_node(architecture)
    labels = qml.numpy.array(np.asarray(labels, dtype=float), requires_grad=False)
    values = qml.numpy.array(np.asarray(values, dtype=float), requires_grad=False)
    optimizer = qml.AdamOptimizer(stepsize=0.025)
    for _ in range(epochs):
        def loss(current_weights, current_readout):
            probabilities = qml.math.stack(  # type: ignore[attr-defined]
                [_probability(qnode, row, current_weights, current_readout) for row in values]
            )
            return qml.numpy.mean((probabilities - labels) ** 2)  # type: ignore[attr-defined]

        weights, readout = optimizer.step(loss, weights, readout)
    return np.asarray(weights), np.asarray(readout)


def train_quantum_models(
    train_values,
    train_labels,
    test_values,
    test_labels,
    models_dir: str | Path,
    reports_dir: str | Path,
    *,
    validation_values=None,
    validation_labels=None,
    history_window: int | None = None,
    seed: int = SEED,
    max_train_rows: int = 96,
    max_test_rows: int = 2700,
    epochs: int = 2,
) -> list[dict]:
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    rng = np.random.default_rng(seed)

    def stratified_indices(labels, cap):
        labels = np.asarray(labels)
        if cap >= len(labels):
            return np.arange(len(labels), dtype=int)
        classes = np.unique(labels)
        per_class = max(1, cap // len(classes))
        selected = []
        for label in classes:
            candidates = np.flatnonzero(labels == label)
            selected.extend(rng.choice(candidates, min(per_class, len(candidates)), replace=False))
        return np.sort(np.asarray(selected[:cap], dtype=int))

    def selected_rows(values, indices):
        subset = values[indices]
        if hasattr(subset, "toarray"):
            subset = subset.toarray()
        return np.asarray(subset, dtype=float)

    train_indices = stratified_indices(train_labels, max_train_rows)
    test_indices = stratified_indices(test_labels, max_test_rows)
    x_train = selected_rows(train_values, train_indices)
    y_train = np.asarray(train_labels)[train_indices]
    x_test = selected_rows(test_values, test_indices)
    y_test = np.asarray(test_labels)[test_indices]
    selector = SelectKBest(score_func=f_classif, k=N_QUBITS)
    selected_train = selector.fit_transform(x_train, y_train)
    selected_test = selector.transform(x_test)
    angle_scaler = MinMaxScaler(feature_range=cast(tuple[float, float], (0.0, float(np.pi))))
    selected_train = angle_scaler.fit_transform(selected_train)
    selected_test = angle_scaler.transform(selected_test)
    selected_train = np.clip(selected_train, 0, np.pi)
    selected_test = np.clip(selected_test, 0, np.pi)
    if validation_values is not None and validation_labels is not None:
        validation_indices = stratified_indices(validation_labels, max_test_rows)
        x_validation = selected_rows(validation_values, validation_indices)
        y_validation = np.asarray(validation_labels)[validation_indices]
        selected_validation = selector.transform(x_validation)
        selected_validation = np.clip(angle_scaler.transform(selected_validation), 0, np.pi)
    else:
        selected_validation = None
        y_validation = None
    joblib.dump({"selector": selector, "angle_scaler": angle_scaler}, models_dir / "quantum_preprocessor.joblib")
    (models_dir / "quantum_config.json").write_text(
        json.dumps(
            {
                "simulator": "PennyLane default.qubit",
                "qubits": N_QUBITS,
                "layers": N_LAYERS,
                "feature_map": "RY AngleEmbedding",
                "vqc_ansatz": "StronglyEntanglingLayers",
                "qnn_ansatz": "trainable RY/RZ layers with ring CNOT and re-uploaded Z angles",
                "measurement": "Pauli-Z expectation per qubit with trainable sigmoid readout",
                "training_sample_cap": max_train_rows,
                "evaluation_sample_cap": max_test_rows,
                "random_seed": seed,
                "hardware": False,
                "training_sample_rows": int(len(y_train)),
                "test_sample_rows": int(len(y_test)),
                "training_fraud_prevalence": float(np.mean(y_train)),
                "test_fraud_prevalence": float(np.mean(y_test)),
                "history_window_steps": history_window,
                "variational_epochs": epochs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    from src.feature_engineering.evaluation.metrics import choose_validation_thresholds, save_evaluation

    results = []
    for architecture, model_name in (("vqc", "variational_quantum_classifier"), ("qnn", "quantum_neural_network")):
        started = time.perf_counter()
        weights, readout = train_variational_model(selected_train, y_train, architecture, epochs=epochs, seed=seed)
        training_seconds = time.perf_counter() - started
        qnode = _quantum_node(architecture)
        if selected_validation is not None:
            validation_probabilities = _predict_probabilities(
                qnode, selected_validation, weights, readout
            )
            medium_threshold, high_threshold = choose_validation_thresholds(
                y_validation, validation_probabilities
            )
        else:
            medium_threshold = high_threshold = 0.5
        started = time.perf_counter()
        probabilities = _predict_probabilities(qnode, selected_test, weights, readout)
        inference_seconds = time.perf_counter() - started
        metrics = save_evaluation(model_name, y_test, probabilities, high_threshold, reports_dir)
        metrics.update(
            {
                "training_seconds": training_seconds,
                "inference_seconds": inference_seconds,
                "evaluation_rows": int(len(y_test)),
                "evaluation_fraud_prevalence": float(np.mean(y_test)),
            }
        )
        (reports_dir / f"{model_name}_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        results.append(metrics)
        np.savetxt(
            reports_dir / f"{model_name}_test_predictions.csv",
            np.column_stack(
                [y_test, (probabilities >= high_threshold).astype(int), probabilities]
            ),
            delimiter=",",
            fmt=["%d", "%d", "%.8f"],
            header="isFraud,predicted_fraud,fraud_probability",
            comments="",
        )
        np.savez_compressed(
            models_dir / f"{model_name}_parameters.npz",
            weights=weights,
            readout=readout,
            architecture=architecture,
            medium_threshold=medium_threshold,
            high_threshold=high_threshold,
        )

    @qml.qnode(_device())
    def overlap(left, right):
        qml.AngleEmbedding(left, wires=range(N_QUBITS), rotation="Y")
        qml.adjoint(qml.AngleEmbedding)(right, wires=range(N_QUBITS), rotation="Y")
        return qml.probs(wires=range(N_QUBITS))

    def kernel(left, right):
        return float(overlap(left, right)[0])

    started = time.perf_counter()
    train_kernel = np.asarray([[kernel(a, b) for b in selected_train] for a in selected_train])
    svm = SVC(kernel="precomputed", class_weight="balanced", probability=True, random_state=seed)
    svm.fit(train_kernel, y_train)
    training_seconds = time.perf_counter() - started
    if selected_validation is not None:
        validation_kernel = np.asarray(
            [[kernel(a, b) for b in selected_train] for a in selected_validation]
        )
        validation_probabilities = svm.predict_proba(validation_kernel)[:, list(svm.classes_).index(1)]
        medium_threshold, high_threshold = choose_validation_thresholds(
            y_validation, validation_probabilities
        )
    else:
        medium_threshold = high_threshold = 0.5
    started = time.perf_counter()
    test_kernel = np.asarray([[kernel(a, b) for b in selected_train] for a in selected_test])
    probabilities = svm.predict_proba(test_kernel)[:, list(svm.classes_).index(1)]
    inference_seconds = time.perf_counter() - started
    metrics = save_evaluation(
        "quantum_support_vector_machine", y_test, probabilities, high_threshold, reports_dir
    )
    metrics.update(
        {
            "training_seconds": training_seconds,
            "inference_seconds": inference_seconds,
            "evaluation_rows": int(len(y_test)),
            "evaluation_fraud_prevalence": float(np.mean(y_test)),
        }
    )
    (reports_dir / "quantum_support_vector_machine_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    results.append(metrics)
    np.savetxt(
        reports_dir / "quantum_support_vector_machine_test_predictions.csv",
        np.column_stack([y_test, (probabilities >= high_threshold).astype(int), probabilities]),
        delimiter=",",
        fmt=["%d", "%d", "%.8f"],
        header="isFraud,predicted_fraud,fraud_probability",
        comments="",
    )
    joblib.dump(
        {
            "model": svm,
            "training_angles": selected_train,
            "medium_risk_threshold": medium_threshold,
            "high_risk_threshold": high_threshold,
            "history_window": history_window,
        },
        models_dir / "quantum_svm.joblib",
    )
    (reports_dir / "quantum_test_indices.json").write_text(
        json.dumps(test_indices.tolist()), encoding="utf-8"
    )
    (reports_dir / "quantum_evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def predict_saved_quantum_model(model_name: str, values, models_dir: str | Path):
    models_dir = Path(models_dir)
    if hasattr(values, "toarray"):
        values = values.toarray()
    values = np.asarray(values, dtype=float)
    preprocessing = joblib.load(models_dir / "quantum_preprocessor.joblib")
    selected = preprocessing["selector"].transform(values)
    if hasattr(selected, "toarray"):
        selected = selected.toarray()
    angles = np.clip(preprocessing["angle_scaler"].transform(selected), 0, np.pi)

    if model_name == "quantum_support_vector_machine":
        saved = joblib.load(models_dir / "quantum_svm.joblib")
        training_angles = saved["training_angles"]

        @qml.qnode(_device())
        def overlap(left, right):
            qml.AngleEmbedding(left, wires=range(N_QUBITS), rotation="Y")
            qml.adjoint(qml.AngleEmbedding)(right, wires=range(N_QUBITS), rotation="Y")
            return qml.probs(wires=range(N_QUBITS))

        kernel = np.asarray(
            [[float(overlap(row, train_row)[0]) for train_row in training_angles] for row in angles]
        )
        classifier = saved["model"]
        probabilities = classifier.predict_proba(kernel)[:, list(classifier.classes_).index(1)]
        return probabilities, saved["medium_risk_threshold"], saved["high_risk_threshold"]

    architecture_by_model = {
        "variational_quantum_classifier": "vqc",
        "quantum_neural_network": "qnn",
    }
    if model_name not in architecture_by_model:
        raise ValueError(f"Unknown quantum model: {model_name}")
    parameter_path = models_dir / f"{model_name}_parameters.npz"
    with np.load(parameter_path) as saved:
        weights = saved["weights"]
        readout = saved["readout"]
        medium_threshold = float(saved["medium_threshold"])
        high_threshold = float(saved["high_threshold"])
    qnode = _quantum_node(architecture_by_model[model_name])
    probabilities = _predict_probabilities(qnode, angles, weights, readout)
    return probabilities, medium_threshold, high_threshold
