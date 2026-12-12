<h1 align="center"> Semantic Segmentation for Autonomous Driving </h1>

<h3 align="center"> End-to-End Pipeline: U-Net with ResNet34, Optuna Hyperparameter Optimization, and TensorRT Real-Time Deployment </h3>

</br>

## :book: Table of Contents

<details open="open">
  <summary>Table of Contents</summary>

1. [➤ About The Project](#about-the-project)
2. [➤ Folder Structure](#folder-structure)
3. [➤ Test Environment](#test-environment)
4. [➤ Implementation Details](#implementation-details)
5. [➤ Cityscapes Dataset](#cityscapes-dataset)
6. [➤ Hyperparameter Tuning (Optuna)](#hyperparameter-tuning)
7. [➤ Results and Discussion](#results-and-discussion)
8. [➤ Conclusion](#conclusion)
9. [➤ References](#references)

</details>

</br>

## :memo: About The Project <a id="about-the-project"></a>

This project tackles the complete lifecycle of a **Semantic Segmentation** system designed for **Autonomous Driving**: from data preprocessing and model design, through rigorous hyperparameter optimization, to real-time deployment on GPU.

The work began with a **custom U-Net trained from scratch** (filter dimensions `[32, 64, 128, 512, 1024]`). This baseline reached a mean IoU of only ~0.20, confirming that training a deep encoder on a limited dataset from random initialization is insufficient for this task. The architecture was then restructured to leverage **Transfer Learning**: the custom encoder was replaced with a pretrained **ResNet34** (ImageNet weights) and a **Gradual Unfreezing** strategy was explored — first unfreezing deeper layers (`layer3` & `layer4` → **0.7080 mIoU**) and subsequently **unfreezing the entire ResNet34 encoder** (`stem` through `layer4`). Combined with multi-scale data augmentation, `512×1024` training crops, and full-resolution validation, this raised the final mIoU to **0.7287**.

The full pipeline is built for **high performance and reproducibility**:
- **PyTorch Lightning** provides the structured training loop with mixed-precision support and metric tracking.
- **Optuna** automates the hyperparameter search with Bayesian sampling and early stopping.
- **Full-resolution validation** evaluates complete `1024×2048` images directly in `bf16-mixed` without overlap-tiling overhead, cutting training time significantly while preserving full spatial context.
- For deployment, the model is exported to **ONNX** and accelerated with **TensorRT**, achieving **~117–119 FPS** — well above real-time requirements.

</br>

> **Note:** This repository uses **Git LFS** to store the pre-trained weights (`best_model.ckpt`). You must have [Git LFS](https://git-lfs.com/) installed prior to cloning to successfully download the file.

</br>

## :file_folder: Folder Structure <a id="folder-structure"></a>

    SemanticSegmentation_AutonomousDriving
    ├── SemanticSegmentation_AutonomousDriving.ipynb   # Main execution notebook
    ├── README.md
    ├── optuna_search.db                               # Optuna study database
    │   
    ├── model
    |   ├── __init__.py                                # Package exports
    |   ├── blocks.py                                  # Shared DownsamplingBlock and UpsamplingBlock modules
    |   ├── custom_unet.py                             # Custom U-Net from scratch (initial baseline)
    |   ├── drive_segmentation_lightning_module.py     # LightningModule: training, validation, scheduling
    |   └── drive_segmentation_model.py                # U-Net with ResNet34 encoder architecture definition
    │   
    ├── utils
    |   ├── __init__.py                                # Package exports
    |   ├── post_training_utils.py                     # Checkpointing, ONNX export, TensorRT inference
    |   ├── preprocessing_utils.py                     # Albumentations pipeline, class weights, label mapping
    |   └── train_models_utils.py                      # Optuna integration, profiling, training orchestration
    │
    ├── cityscapes_datamodule.py                       # PyTorch Lightning DataModule for Cityscapes
    ├── dice_crossentropy_loss.py                      # Custom Dice + Cross-Entropy combined loss
    │
    ├── best_model                                     # Saved PyTorch checkpoints and ONNX model
    ├── Cityscapes_data                                # Raw Cityscapes dataset (not included in repo)
    └── output_predictions_onnx                        # Inference output: colored masks and overlays

</br>

## :computer: Test Environment <a id="test-environment"></a>

The project was developed and tested under the following hardware and software configuration:

* **Processor (CPU)**: Intel Core i9-12900K up to 5.2 GHz Max Turbo (16 cores, 24 threads)
* **Memory (RAM)**: 32 GB DDR5 at 5600 MHz
* **Graphics Card (GPU)**: NVIDIA GeForce RTX 3080 Ti with 12 GB VRAM
* **Operating System**: Ubuntu 24.04 (64-bit)
* **Python Version**: 3.12.7
* **Key Libraries and Dependencies**:
  * CUDA 12.8 / cuDNN 9.10.02
  * albumentations 2.1.0
  * torch 2.9.1+cu128
  * torchvision 0.24.1
  * torchmetrics 1.8.2
  * lightning 2.6.1
  * optuna 4.7.0
  * tensorboard 2.6.4
  * onnxruntime-gpu 1.26.0
  * tensorrt 10.16.1.11
</br>

## :brain: Implementation Details <a id="implementation-details"></a>

To maximize semantic segmentation performance and training stability, several advanced techniques were implemented:

- **Data Augmentation Pipeline**: A robust multi-scale preprocessing and augmentation pipeline is implemented using `Albumentations`. Training applies `RandomScale` (`0.5×` to `2.0×`) followed by `PadIfNeeded` and `512×1024` random cropping (preserving the native `1:2` Cityscapes aspect ratio), horizontal flipping, subtle `ShiftScaleRotate`, color jittering, environmental robustness effects (`CLAHE`, `RandomShadow`, `RandomFog`, `RandomRain`), and moderate Gaussian blur/sharpening.
- **Model Architecture**: A robust **U-Net** decoder paired with a pretrained **ResNet34** encoder. Support for gradient checkpointing is included to minimize VRAM usage, allowing for larger batch sizes. The code also allows for generating a custom U-Net architecture with a variable number of encoder and decoder layers. The decoder convolutional weights are initialized using **Kaiming Normal (He)** initialization for optimal gradient flow with ReLU activations.
- **Gradual Unfreezing / Full Encoder Fine-Tuning**: The training loop is designed so the ResNet34 encoder starts frozen to allow the custom decoder to stabilize. At a scheduled epoch (`unfreeze_epoch`), all pretrained encoder stages (`stem`, `layer1`, `layer2`, `layer3`, and `layer4` bottleneck) are unfrozen with differential learning rates, adapting both early high-resolution edge filters and deep semantic representations directly to Cityscapes street scenes (extending the earlier partial fine-tuning of `layer3` & `layer4`). Alternatively, the encoder can remain completely frozen for the entire training process.
- **Loss Function**: A custom `DiceCrossEntropyLoss` is utilized that combines **Dice Loss** (excellent for handling extreme class imbalance) with standard **Cross-Entropy Loss**. Both loss components share a single `log_softmax` computation and run explicitly in `float32` precision (`autocast(enabled=False)`) to prevent `bfloat16` underflow/overflow `NaN`s on rare or absent classes. Class weights are pre-computed using the **ENet** method to further penalize misclassifications of rare classes.
- **Optimizer (AdamW with Differential Learning Rates)**: The **AdamW** optimizer is configured with separate learning rate groups — a lower rate for the pretrained encoder and a higher rate for the decoder — to prevent catastrophic forgetting of ImageNet features while allowing the decoder to learn rapidly.
- **Learning Rate Scheduling**: An advanced `SequentialLR` scheduler is used. It starts with a `LinearLR` warmup to stabilize initial noisy gradients, followed by a `CosineAnnealingLR` schedule to navigate local minima and ensure optimal convergence.
- **Gradient Clipping**: Global gradient clipping (`gradient_clip_val=1.0`) is applied to prevent exploding gradients, ensuring stable convergence during the complex multi-component loss optimization.
- **Full-Resolution Validation**: Validation evaluates complete `1024×2048` Cityscapes images directly in `bf16-mixed` (`batch_size=4`), eliminating the overhead of overlap-tiling while keeping full scene context *(the previous overlap-tiling with 2D Gaussian blending implementation is preserved commented in code for reference)*.


### Hardware & Performance Optimizations
To significantly reduce training time and memory overhead, several low-level PyTorch and hardware optimizations were integrated:
- **PyTorch 2.0 Compilation (`torch.compile`)**: Both the model and loss are compiled using `torchinductor` with `dynamic=False` to generate static-shape graphs without graph breaks or symbolic shape overhead, along with `fx_graph_cache`, `memory_planning`, `epilogue_fusion`, and `conv_1x1_as_mm`. Upon unfreezing encoder layers during training, `torch.compiler.reset()` and recompilation ensure AOTAutograd includes the newly unfrozen layers in the compiled backward graph.
- **Tensor Cores & Precision Optimizations**: Matrix multiplication precision is explicitly lowered to use TF32 and bfloat16 (`torch.set_float32_matmul_precision('medium')` and `cudnn.allow_tf32 = True`), vastly accelerating convolutions on the Ampere GPU.
- **cuDNN Auto-Tuning**: `torch.backends.cudnn.benchmark = True` is enabled to automatically search and find the most efficient convolution algorithms for the specific input sizes during runtime.
- **Channels-Last Memory Format**: The model and input tensors are converted to `torch.channels_last` (NHWC), avoiding redundant layout copies in the decoder and providing substantial speedups on NVIDIA Tensor Cores for convolutional operations compared to the default NCHW format.
- **Mixed Precision (`bf16-mixed`)**: Training and evaluation utilize BFloat16 mixed precision via PyTorch Lightning, while keeping the loss computation in FP32 for numerical stability.
- **ONNX Runtime I/O Binding**: During deployment/inference, memory transfer overhead is drastically reduced by using ONNX Runtime's `IOBinding` and `OrtValue` structures, pushing image batches directly into GPU memory (`device_type="cuda"`) without intermediate CPU buffers.
- **Dataloader Bottleneck Reduction**: Data loaders are configured with `pin_memory=True`, `persistent_workers=True`, separate train/val worker counts, and `prefetch_factor=2` to keep the GPU fed while controlling `/dev/shm` usage. Between Optuna trials, active persistent worker pools are explicitly shut down (`_shutdown_workers()`) to prevent RAM/shared-memory leaks after pruned trials. OpenCV's internal thread pool is also disabled (`cv2.setNumThreads(0)`) to avoid thread contention with PyTorch workers.
- **PyTorch Profiler**: Used systematically to identify and eliminate CPU/CUDA execution bottlenecks and memory leaks during the development phase.

</br>

## :zap: Cityscapes Dataset <a id="cityscapes-dataset"></a>

The **Cityscapes Dataset** is a large-scale benchmark for semantic understanding of urban street scenes. It provides pixel-level annotations for **19 semantic classes** grouped into categories:

| Category | Classes |
|---|---|
| **Flat** | Road, Sidewalk |
| **Human** | Person, Rider |
| **Vehicle** | Car, Truck, Bus, Train, Motorcycle, Bicycle |
| **Construction** | Building, Wall, Fence |
| **Object** | Pole, Traffic Light, Traffic Sign |
| **Nature** | Vegetation, Terrain |
| **Sky** | Sky |

Due to the extreme variation in pixel frequencies (roads occupy vastly more pixels than traffic lights), **class weighting** is critical. This project is configured to compute class weights dynamically using three distinct methods: **inverse frequency**, **median frequency balancing**, and **ENet** logarithmic balancing (`1 / ln(c + freq)`).

Additionally, a custom **label remapping** is implemented that efficiently converts the original 34 Cityscapes class IDs into the 19 training IDs (mapping all unlabeled/void classes to `ignore_index=255`), using a safe 256-entry lookup tensor to prevent CUDA indexing errors.

</br>

## :test_tube: Hyperparameter Tuning (Optuna) <a id="hyperparameter-tuning"></a>

Given the complexity of the architecture and the custom loss function, manual tuning would be highly inefficient. An automated, Bayesian-driven hyperparameter search was conducted using **Optuna**. The search leverages the **Tree-structured Parzen Estimator (TPE)** sampler for efficient space exploration, and an **ASHA (Successive Halving)** pruner to prematurely terminate unpromising trials and save massive amounts of compute time.

For each fine-tuning regime (partial and full encoder unfreezing), 35 distinct trials were evaluated to discover the optimal configuration across several dimensions, due to the large combination of hyperparameters. The search space and fixed parameters were established as follows:

- **Fixed Training Parameters**: `max_epochs` (80), `batch_size` (16), `weight_decay` (1e-5), `crop_size` (512x1024), `use_checkpointing` (disabled), and ENet-based class weighting.
- **Optimization Parameters**: Learning rates for the encoder (`1e-5` to `1e-4`, step `1e-5`) and decoder (`1e-4` to `1e-3`, step `1e-4`), along with the length of the warmup phase (`5` or `10` epochs).
- **Regularization**: Dropout probabilities (`0.0` to `0.3`, step `0.1`) and gradient accumulation steps (`1`, `2`, or `4`).
- **Architectural Dynamics**: The precise training epoch to unfreeze the pretrained ResNet34 encoder (`10` to `70`, step `10`) — initially `layer3` & `layer4` (partial unfreezing), and in the latest study the entire encoder (`stem` through `layer4`).
- **Loss Balancing**: The weighting ratio between the Dice Loss and Cross-Entropy Loss (`weight_dice` from `0.1` to `0.8`, step `0.1`).

An earlier exploratory study with a **fully frozen** encoder (`unfreeze_epoch=None`) served as an initial transfer-learning baseline (~0.5876 mIoU), confirming that unfreezing pretrained encoder layers is essential for higher accuracy.

This automated approach ensures the hyperparameters were rigorously optimized for the specific challenges of the Cityscapes dataset without introducing subjective bias.

### Optuna Studies

To highlight the impact of each stage of the pipeline, the progression across the Optuna studies (35 valid trials each) is summarized below:

1. **Previous Partially Frozen Study (`512×512` crops + overlap-tiling validation)**: reached a peak validation mIoU of **0.6279** (Trial #15).
2. **Partially Frozen Study (`512×1024` crops + multi-scale & environmental augmentations + full-resolution validation)**: raised the validation mIoU by **+8.01 points** to **0.7080** (Trial #33), with 6 distinct trials surpassing the 0.70 mIoU mark.
3. **Full Encoder Unfreeze Study (`512×1024` crops + full ResNet34 unfreezing)**: raised the peak validation mIoU by another **+2.07 points** to **0.7287** (Trial #11, epoch 75; **+10.08 points** over the `512×512` baseline), completing all 35 trials in ~14.9 hours with zero failures and 3 trials exceeding `0.725` mIoU (`0.7287`, `0.7274`, `0.7257`).

**1. Partially Frozen — Previous Baseline (`512×512`)**
![Optuna Partially Frozen Study - Previous Baseline (512x512)](images/Optuna_Partially_Frozen.png)

**2. Partially Frozen — New Augmentation & `512×1024`**
![Optuna Partially Frozen Study - New Augmentation & 512x1024](images/Optuna_Partially_Frozen_newAugmen_512x1024.png)

**3. Full Encoder Unfreeze — New Augmentation & `512×1024`**
![Optuna Full Encoder Unfreeze Study - New Augmentation & 512x1024](images/Optuna_Full_Unfreeze_newAugmen_512x1024.png)


</br>

## :mag_right: Results and Discussion <a id="results-and-discussion"></a>

### Model Performance

The best U-Net + ResNet34 configuration — combining **full ResNet34 encoder unfreezing**, `512×1024` training crops, the upgraded multi-scale & environmental data augmentation pipeline, and full-resolution (`1024×2048`) validation — was discovered via Optuna (Trial #11, epoch 75: `grad_accum=1`, `warmup_epochs=10`, `unfreeze_epoch=10`, `enc_learning_rate=1e-4`, `dec_learning_rate=2e-4`, `dropout_prob=0.0`, `weight_dice=0.1`), achieving a validation **mean IoU of 0.7287** (**+2.07 points** over the `0.7080` partially-frozen model and **+10.08 points** over the `512×512` baseline) using the macro-averaged `MulticlassJaccardIndex` metric across all 19 Cityscapes classes. Boundary sharpness also improved measurably, with **Boundary mIoU (±5 px)** rising from `0.4663` to **0.4824** (+1.61 points).

The table below compares the per-class Intersection over Union (IoU) on the full 500-image Cityscapes validation set across all three milestones:

| Class | Baseline (`512×512`) | Partial Unfreeze (`512×1024`) | **Full Unfreeze (`512×1024`)** | **Gain vs Partial** | Frequency |
|---|---|---|---|---|---|
| **Global mIoU** | **0.6279** | **0.7080** | **0.7287** | **+0.0207** | |
| Road | 0.9485 | 0.9620 | **0.9671** | +0.0051 | 37.65% |
| Sidewalk | 0.6915 | 0.7625 | **0.7922** | +0.0297 | 5.41% |
| Building | 0.8710 | 0.8966 | **0.9041** | +0.0075 | 21.92% |
| Wall | 0.3513 | 0.4869 | **0.5657** | **+0.0788** | 0.73% |
| Fence | 0.3935 | 0.5165 | **0.5583** | **+0.0418** | 0.82% |
| Pole | 0.5158 | 0.5525 | **0.5762** | +0.0237 | 1.48% |
| Traffic Light | 0.5912 | **0.6331** | 0.6116 | -0.0215 | 0.20% |
| Traffic Sign | 0.6995 | **0.7313** | 0.7169 | -0.0144 | 0.67% |
| Vegetation | 0.8898 | 0.9025 | **0.9069** | +0.0044 | 17.32% |
| Terrain | 0.4914 | 0.5625 | **0.5920** | +0.0295 | 0.83% |
| Sky | 0.9006 | 0.9044 | **0.9121** | +0.0077 | 3.35% |
| Person | 0.7381 | 0.7722 | **0.7806** | +0.0084 | 1.30% |
| Rider | 0.5230 | 0.5890 | **0.6020** | +0.0130 | 0.22% |
| Car | 0.8992 | 0.9264 | **0.9328** | +0.0064 | 6.51% |
| Truck | 0.3254 | **0.5936** | 0.5901 | -0.0035 | 0.30% |
| Bus | 0.5785 | 0.7807 | **0.8051** | +0.0244 | 0.39% |
| Train | 0.3367 | 0.5691 | **0.6945** | **+0.1254** | 0.11% |
| Motorcycle | 0.4719 | 0.5859 | **0.6016** | +0.0157 | 0.08% |
| Bicycle | 0.7127 | 0.7246 | **0.7346** | +0.0100 | 0.71% |

> **Per-class trade-off note:** Full encoder unfreezing improves **16 out of 19 classes** over the partially-frozen model (and **19/19** over the `512×512` baseline), with major jumps in `train` (+12.54 pts), `wall` (+7.88 pts), `fence` (+4.18 pts), `sidewalk` (+2.97 pts), `terrain` (+2.95 pts), `bus` (+2.44 pts), and `pole` (+2.37 pts), as well as all vulnerable road user classes (`person`, `rider`, `motorcycle`, `bicycle`). The slight regressions in `traffic light` (-2.15 pts) and `traffic sign` (-1.44 pts) stem from the lower `weight_dice=0.1` selected by Optuna in Trial #11 (versus `weight_dice=0.6` in Trial #33), as higher Dice weighting prioritizes small-object overlap while lower Dice weighting favors structural and large-vehicle classes.

</br>

Below are examples of the model's predictions on 3 randomly selected images from the validation dataset:

![Prediction Examples](images/output_example.png)

As seen in the examples above, the model generally performs very well but occasionally struggles with predicting sharp borders between different classes and can produce minor visual artifacts.

### ONNX and TensorRT Deployment

For real-world deployment, a self-contained **wrapper module** is designed that bakes the ImageNet normalization and `argmax` class decoding directly into the computational graph. The model is then exported to **ONNX** (opset 21, FP16 precision, dynamic batch axis) and accelerated through the **TensorRT Execution Provider** with engine caching for instant cold-start loading.

**Inference Benchmarks (RTX 3080 Ti — 1024×2048 images):**

| Metric | Value |
|---|---|
| Average time per frame | 8.52 ms *(8.42 ms pure evaluation)* |
| Median time per frame | 8.30 ms |
| Throughput | **117.4 FPS** *(118.8 FPS pure evaluation)* |

This TensorRT conversion yielded a massive acceleration suitable for real-time video feeds, with **zero inference overhead** from full encoder unfreezing. Crucially, the validation mIoU remains virtually identical to the native PyTorch baseline (**0.7285** vs **0.7287**) without any meaningful performance loss. This was achieved by converting the model weights to FP16 (`model.half()`) prior to the ONNX export, which also significantly boosts inference speed by maximizing hardware-level half-precision acceleration on the GPU.


### Ongoing Work

With **Full Encoder Unfreezing** completed (`0.7080 → 0.7287` mIoU at identical inference speed), the next step focuses on pushing fine boundary sharpness and small-object accuracy even further:

1. **Full-Resolution (`1:1`) Skip Connection**: Adding a lightweight convolutional skip block at the original input resolution (before the stride-2 ResNet34 stem) and connecting it directly to the final decoder upsampling stage to recover sharper road, sidewalk, pole, traffic light, and traffic sign boundaries.

</br>

## :bulb: Conclusion <a id="conclusion"></a>

This project demonstrates a complete, production-grade pipeline for semantic segmentation tailored for autonomous driving scenarios:

1. **Architecture Design** — Systematic progression from a custom U-Net baseline (~0.20 mIoU) to a Transfer Learning approach with ResNet34, multi-scale `512×1024` training, and full encoder unfreezing, achieving a **3.6× improvement in mIoU (0.7287)**.
2. **Training Engineering** — Extensive use of `bf16-mixed` precision, `torch.compile`, channels-last memory, full-resolution validation, and cuDNN auto-tuning to maximize GPU utilization.
3. **Hyperparameter Optimization** — Rigorous Bayesian search with Optuna (TPE + ASHA) across **35-trial studies**, covering multiple hyperparameter dimensions simultaneously.
4. **Real-Time Deployment** — ONNX export with TensorRT acceleration delivering **117+ FPS** at full Cityscapes resolution, meeting the strict latency requirements of autonomous driving systems.

</br>

## :link: References <a id="references"></a>

- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*. https://doi.org/10.1007/978-3-319-24574-4_28
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*. https://doi.org/10.1109/CVPR.2016.90
- Cordts, M., Omran, M., Ramos, S., et al. (2016). The Cityscapes Dataset for Semantic Urban Scene Understanding. *CVPR*. https://doi.org/10.1109/CVPR.2016.350
- Paszke, A., Chaurasia, A., Kim, S., & Culurciello, E. (2016). ENet: A Deep Neural Network Architecture for Real-Time Semantic Segmentation. https://arxiv.org/abs/1606.02147
- Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *NeurIPS*. https://arxiv.org/abs/1912.01703
- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD*. https://doi.org/10.1145/3292500.3330701
- Buslaev, A., Iglovikov, V., Khvedchenya, E., Parinov, A., Druzhinin, M., & Kalinin, A. (2020). Albumentations: Fast and Flexible Image Augmentations. *Information*, 11(2), 125. https://doi.org/10.3390/info11020125
- NVIDIA CUDA Toolkit: https://developer.nvidia.com/cuda-toolkit
- NVIDIA TensorRT: https://developer.nvidia.com/tensorrt
- PyTorch Lightning: https://lightning.ai/docs/pytorch/stable/
- ONNX Runtime: https://onnxruntime.ai/
