
"""Train the classifier and tabulate accuracy vs size vs latency for
fp32, int8-quantised, pruned, and pruned+int8 variants. Writes results.json.
"""
import json
from pathlib import Path

from src.data import CLASSES, make_dataset, train_test_split
from src.model import (ConvMLPClassifier, apply_int8, apply_pruning,
                       measure_latency_ms, model_size_bytes,
                       prune_and_finetune)


def variant_row(name, model, X_test, y_test, bytes_per_weight, sparse):
    return {
        "variant": name,
        "test_accuracy": round(model.accuracy(X_test, y_test), 4),
        "model_size_kb": round(model_size_bytes(model, bytes_per_weight, sparse) / 1024, 2),
        "nonzero_weights": int(sum(int((w != 0).sum()) for w in model.weights())),
        "latency_ms_per_image": round(measure_latency_ms(model, X_test), 4),
    }


def main() -> None:
    X, y = make_dataset(n_per_class=600, seed=21)
    X_train, y_train, X_test, y_test = train_test_split(X, y)
    model = ConvMLPClassifier(hidden=64)
    losses = model.fit(X_train, y_train, epochs=40)
    print(f"train loss {losses[0]:.4f} -> {losses[-1]:.4f}; "
          f"test accuracy {model.accuracy(X_test, y_test):.4f}")

    rows = [
        variant_row("fp32 dense", model, X_test, y_test, 4, False),
        variant_row("int8 weights", apply_int8(model), X_test, y_test, 1, False),
        variant_row("pruned 50%", apply_pruning(model, 0.50), X_test, y_test, 4, True),
        variant_row("pruned 75%", apply_pruning(model, 0.75), X_test, y_test, 4, True),
        variant_row("pruned 90%", apply_pruning(model, 0.90), X_test, y_test, 4, True),
        variant_row("pruned 75% + fine-tuned",
                    prune_and_finetune(model, 0.75, X_train, y_train),
                    X_test, y_test, 4, True),
        variant_row("pruned 75% + fine-tuned + int8",
                    apply_int8(prune_and_finetune(model, 0.75, X_train, y_train)),
                    X_test, y_test, 1, True),
    ]
    for row in rows:
        print(row)
    results = {
        "data": "synthetic 16x16 shape images (circle/square/triangle/cross), "
                "2400 images, 75/25 split",
        "classes": CLASSES,
        "train_loss_first_epoch": round(losses[0], 4),
        "train_loss_last_epoch": round(losses[-1], 4),
        "tradeoff_table": rows,
        "note": "Latency is dense numpy inference on this machine; pruning "
                "shrinks storage but does not speed up dense matmul without "
                "sparse kernels, and int8 here is weight-only (dequantised "
                "before compute), so latency is expected to stay flat.",
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print("Wrote results.json")


if __name__ == "__main__":
    main()
