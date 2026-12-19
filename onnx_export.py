
"""OPTIONAL ONNX export -- NOT RUN in this project.

onnx is not installed in the development environment, so this script is
provided as a guarded sketch of the deployment path and has not been
executed or verified. It exports only the MLP head (the conv filter bank
would become a Conv node in a real export). Do not cite it as working.
"""
import sys

try:
    import onnx  # noqa: F401
    from onnx import helper, TensorProto
except ImportError:
    print("onnx is not installed; this optional export was not run.")
    sys.exit(0)


def main() -> None:  # pragma: no cover - not executed without onnx
    raise NotImplementedError(
        "Sketch only: build a Gemm->Relu->Gemm graph from the trained "
        "W1/b1/W2/b2 weights with onnx.helper and save as model.onnx.")


if __name__ == "__main__":
    main()
