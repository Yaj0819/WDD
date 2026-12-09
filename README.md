# WDD-UNet: A U-Net-Based Abdominal Multi-Organ Segmentation Network with Wavelet-Domain Dual-Branch VSSM

## Description

**WDD-UNet** is a U-Net-based deep learning network designed for **abdominal multi-organ segmentation**, incorporating a Wavelet-Domain Dual-Branch Visual State Space Model (VSSM).

## Dataset Information

This project primarily uses the following abdominal multi-organ segmentation datasets:

- **Synapse**
- **BTCV**

## Code Information

The codebase contains the core network implementation files:

- **Encoder** (`encoder.py`): Feature extraction backbone modules.
- **Decoder** (`decoder.py`): Feature reconstruction and segmentation head modules.
- **VM-UNet & VMamba modules** (`vmunet.py`, `vmamba.py`): Visual State Space Model (VSSM) and VM-UNet architectural components.

## Usage

1. Prepare the **Synapse** and **BTCV** datasets.
2. Import and instantiate the encoder, decoder, and VM-UNet/VMamba modules from the corresponding `.py` files to run training or inference.

## Requirements

The required Python environment and dependencies are consistent with **VM-UNet** (such as PyTorch, `timm`, `triton`, `causal-conv1d`, and `mamba-ssm`).
