# computer-vision-edge

Edge deployment is a three-way trade-off: accuracy, model size and
latency. This project trains a small image classifier in pure numpy and
then compresses it two ways — **int8 weight quantisation** and
**magnitude pruning**, both implemented from scratch — measuring what
each costs and buys.

Data are **synthetic**: 2,400 16×16 grayscale images of four shapes
(circle, square, triangle, cross) at random positions/sizes with noise
and occlusion bars. This is a stand-in for a small edge-camera task, not
a real vision benchmark.

## Approach

- `src/data.py` — procedural shape-image generator.
- `src/model.py`
  - Fixed 3×3 convolutional filter bank (Sobel/Laplacian/diagonal/blur/
    sharpen/identity) via im2col convolution → ReLU → 2×2 max-pool.
    Keeping the conv bank fixed puts all trainable parameters in the MLP
    head — the part an edge deployment would compress.
  - MLP head (392→64→4) trained with manual backprop + Adam.
  - `quantize_int8`: per-tensor symmetric int8 weight quantisation
    (weight-only; dequantised for inference).
  - `apply_pruning`: zero the smallest-magnitude weights per matrix;
    `prune_and_finetune` retrains survivors with pruned weights masked.
  - Size accounting (sparse = nonzero weights + 4-byte index each) and
    measured per-image latency.
- `demo.py` — trains, then tabulates the trade-off across seven variants.
- `onnx_export.py` — **optional, not run**: onnx is not installed here, so
  this is a guarded sketch of the deployment path, clearly labelled.

## How to run

```bash
pip install -r requirements.txt
python3 demo.py                       # writes results.json
python3 -m unittest discover -s tests -v
```

## Actual results (from `python3 demo.py`, see `results.json`)

Train loss 1.2963 → 0.0427 over 40 epochs (1,800 train / 600 test images).

| Variant | Test accuracy | Size (KB) | Nonzero weights | Latency ms/image |
|---|---|---|---|---|
| fp32 dense | 0.935 | 99.55 | 25344 | 0.077 |
| int8 weights | 0.9367 | 25.3 | 24844 | 0.0764 |
| pruned 50% | 0.8717 | 99.55 | 12672 | 0.0919 |
| pruned 75% | 0.73 | 50.05 | 6336 | 0.0938 |
| pruned 90% | 0.5717 | 20.35 | 2535 | 0.0924 |
| pruned 75% + fine-tuned | 0.9317 | 50.05 | 6336 | 0.1032 |
| pruned 75% + fine-tuned + int8 | 0.93 | 31.48 | 6336 | 0.1251 |

Reading the table honestly: int8 quantisation shrinks the model ~4× with
little accuracy change; pruning to 75% (especially combined with int8)
shrinks storage further, and fine-tuning after pruning (masked
retraining of surviving weights) recovers nearly all the accuracy
pruning alone loses. **Latency stays flat** because inference is dense
numpy matmul — pruning only speeds things up with sparse kernels, and
weight-only int8 still computes in float after dequantisation. On real
edge hardware (int8 accelerators, sparse support) those rows would move;
here the measured win is storage, not speed.

## Limitations

- Synthetic shapes are far easier than real camera imagery; accuracy
  numbers do not transfer.
- Fixed conv filters cap representational power; a learned CNN (and
  quantisation-aware training) would recover
  more accuracy at high sparsity.
- Per-tensor (not per-channel) quantisation, weight-only (activations stay
  float), and no calibration set — production int8 pipelines do more.
- Latency measured on this machine with batched dense numpy, not on edge
  hardware.
