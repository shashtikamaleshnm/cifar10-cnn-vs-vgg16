# CIFAR-10: Custom CNN vs VGG16

Image classification on CIFAR-10, comparing a small CNN built from scratch with a VGG16 model pre-trained on ImageNet (transfer learning + fine-tuning).

The models are compared on:
- validation and test accuracy
- parameter efficiency (total / trainable parameters, model size)
- inference latency (single image and batch of 256)

Both models use the same data split, augmentation, batch size and callbacks so the comparison is fair.

## Results

| Model | Total params | Test accuracy | Latency (1 image) | Throughput (batch 256) |
|---|---|---|---|---|
| Custom CNN | 306K | 86.9% | 1.0 ms | ~32K images/s |
| VGG16 (transfer) | 14.8M | 86.6% | 3.3 ms | ~10K images/s |

The custom CNN matches VGG16's accuracy with 49x fewer parameters and is about 3x faster. VGG16 was designed for 224x224 images, so at 32x32 it loses most of its spatial information before the classifier, and it also overfit heavily during fine-tuning (98.7% train vs ~88% validation accuracy).

Latency was measured on an NVIDIA RTX 2060.

Full results, training curves and confusion matrices are in the notebook.

## Approach

**Custom CNN** - 3 conv blocks (32 -> 64 -> 128 filters), each with two Conv-BatchNorm-ReLU layers, max pooling and dropout, followed by global average pooling and a small dense head.

**VGG16** - ImageNet weights without the top, new dense head for 10 classes. Trained in two stages: first only the head with the base frozen, then fine-tuning block4 and block5 with a low learning rate.

## Running it

Requires Python 3.12 and an NVIDIA GPU with drivers installed (it also runs on CPU, just slower). The steps below use [uv](https://docs.astral.sh/uv/) to set up Python 3.12.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
jupyter lab
```

Then open `cifar10_cnn_vs_vgg16.ipynb` and run all cells. The CIFAR-10 dataset and VGG16 weights are downloaded automatically by Keras on the first run.
