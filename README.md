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

The work began with a **custom U-Net trained from scratch** (filter dimensions `[32, 64, 128, 512, 1024]`). This baseline reached a mean IoU of only ~0.20, confirming that training a deep encoder on a limited dataset from random initialization is insufficient for this task. The architecture was then restructured to leverage **Transfer Learning**: the custom encoder was replaced with a pretrained **ResNet34** (ImageNet weights) with **Gradual Unfreezing** (`layer3` & `layer4` → **0.7080 mIoU**), and then extended with a **32-channel Full-Resolution (`1:1`) Skip Connection** operating directly at native input resolution before the stride-2 ResNet34 stem. Combined with multi-scale data augmentation, `512×1024` training crops, and full-resolution validation, this raised validation mIoU to **0.7205** (**0.4868** Boundary mIoU at ±5 px and **0.7310** mIoU across the 12 core driving-critical classes).

The full pipeline is built for **high performance and reproducibility**:
- **PyTorch Lightning** provides the structured training loop with mixed-precision support and metric tracking.
- **Optuna** automates the hyperparameter search with Bayesian sampling and early stopping.
- **Full-resolution validation** evaluates complete `1024×2048` images directly in `bf16-mixed` without overlap-tiling overhead, cutting training time significantly while preserving full spatial context.
- For deployment, the model is exported to **ONNX** and accelerated with **TensorRT**, achieving **~100–101.5 FPS** at full `1024×2048` resolution — well above real-time requirements.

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
    |   └── drive_segmentation_model.py                # U-Net with ResNet34 encoder + 32-ch full-res (1:1) skip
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
- **Model Architecture**: A robust **U-Net** decoder paired with a pretrained **ResNet34** encoder and a **32-channel Full-Resolution (`1:1`) Skip Connection** (`2 × [Conv3×3 + BatchNorm2d + ReLU]`, `3 → 32 → 32`) placed in parallel to the stride-2 ResNet34 stem. Because ResNet34 downsamples immediately in its first `7×7` stride-2 layer, this skip branch restores native `H × W` spatial detail directly into the final upsampling stage (`Up5`: `32 + 32 → 32`), mirroring the top skip connection of the original U-Net paper. The full-resolution skip block lives outside `self.encoder` so its Kaiming-initialized weights train from epoch 0 alongside the decoder. The standalone scratch U-Net baseline is preserved separately in `model/custom_unet.py`.
- **Gradual Unfreezing / Partial Fine-Tuning**: The training loop is designed so the ResNet34 encoder starts frozen to allow the custom decoder and full-resolution skip block to stabilize. Specific deeper layers (`layer3` and `layer4` bottleneck) are then unfrozen at a scheduled epoch, which noticeably improves the model's performance. Alternatively, it can remain completely frozen for the entire training process.
- **Loss Function**: A custom `DiceCrossEntropyLoss` is utilized that combines **Dice Loss** (excellent for handling extreme class imbalance) with standard **Cross-Entropy Loss**. Both loss components share a single `log_softmax` computation and run explicitly in `float32` precision (`autocast(enabled=False)`) to prevent `bfloat16` underflow/overflow `NaN`s on rare or absent classes. Class weights are pre-computed using the **ENet** method to further penalize misclassifications of rare classes.
- **Optimizer (AdamW with Differential Learning Rates)**: The **AdamW** optimizer is configured with separate learning rate groups — a lower rate for the pretrained ResNet34 encoder and a higher rate for the decoder and full-resolution skip block — to prevent catastrophic forgetting of ImageNet features while allowing randomly initialized layers to learn rapidly.
- **Learning Rate Scheduling**: An advanced `SequentialLR` scheduler is used. It starts with a `LinearLR` warmup to stabilize initial noisy gradients, followed by a `CosineAnnealingLR` schedule to navigate local minima and ensure optimal convergence.
- **Gradient Clipping**: Global gradient clipping (`gradient_clip_val=1.0`) is applied to prevent exploding gradients, ensuring stable convergence during the complex multi-component loss optimization.
- **Full-Resolution Validation**: Validation evaluates complete `1024×2048` Cityscapes images directly in `bf16-mixed` (`batch_size=4`), eliminating the overhead of overlap-tiling while keeping full scene context *(the previous overlap-tiling with 2D Gaussian blending implementation is preserved commented in code for reference)*.


### Hardware & Performance Optimizations
To significantly reduce training time and memory overhead, several low-level PyTorch and hardware optimizations were integrated:
- **PyTorch 2.0 Compilation (`torch.compile`)**: Both the model and loss are compiled using `torchinductor` with `dynamic=False` to generate static-shape graphs without graph breaks or symbolic shape overhead, along with `fx_graph_cache`, `memory_planning`, `epilogue_fusion`, and `conv_1x1_as_mm`. Upon unfreezing encoder layers during training — and at the end of every Optuna trial — `torch.compiler.reset()` (paired with `PYTORCH_ALLOC_CONF="expandable_segments:True"`, `torch.cuda.empty_cache()`, and `torch.cuda.ipc_collect()`) prevents Dynamo cache accumulation and CUDA allocator fragmentation across consecutive trials.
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

For the partially unfrozen studies, 35 distinct trials were evaluated to discover the optimal configuration across several dimensions, due to the large combination of hyperparameters. The search space and fixed parameters were established as follows:

- **Fixed Training Parameters**: `max_epochs` (80), `batch_size` (16), `weight_decay` (1e-5), `crop_size` (512x1024), `use_checkpointing` (disabled), and ENet-based class weighting.
- **Optimization Parameters**: Learning rates for the encoder (`1e-5` to `1e-4`, step `1e-5`) and decoder (`1e-4` to `1e-3`, step `1e-4`), along with the length of the warmup phase (`5` or `10` epochs).
- **Regularization**: Dropout probabilities (`0.0` to `0.3`, step `0.1`) and gradient accumulation steps (`1`, `2`, or `4`).
- **Architectural Dynamics**: The precise training epoch to unfreeze the ResNet34 encoder layers 3 and 4 (bottleneck) (`10` to `70`, step `10`) for partial fine-tuning.
- **Loss Balancing**: The weighting ratio between the Dice Loss and Cross-Entropy Loss (`weight_dice` from `0.1` to `0.8`, step `0.1`).

An earlier exploratory study with a **fully frozen** encoder (`unfreeze_epoch=None`) served as an initial transfer-learning baseline (~0.5876 mIoU), confirming that partial unfreezing of deeper encoder layers is essential for higher accuracy.

This automated approach ensures the hyperparameters were rigorously optimized for the specific challenges of the Cityscapes dataset without introducing subjective bias.

### Optuna Studies

To highlight the impact of each stage of the pipeline, the progression across the **partially unfrozen** Optuna studies (35 valid trials each) is summarized below:

1. **Previous Partially Frozen Study (`512×512` crops + overlap-tiling validation)**: reached a peak validation mIoU of **0.6279** (Trial #15).
2. **Partially Frozen Study (`512×1024` crops + multi-scale & environmental augmentations + full-resolution validation)**: raised the validation mIoU by **+8.01 points** to **0.7080** (Trial #33), with 6 distinct trials surpassing the 0.70 mIoU mark.
3. **Partially Frozen + Full-Resolution (`1:1`) Skip Connection Study (`512×1024`, 32-ch `1:1` skip)**: raised the peak validation mIoU by another **+1.25 points** to **0.7205** (Trial #33, epoch 76; **+9.26 points** over the `512×512` baseline), with **9 completed trials exceeding `0.71` mIoU** (`0.7204`, `0.7182`, `0.7165`, `0.7163`, `0.7141`, `0.7138`, `0.7132`, `0.7122`, `0.7115`) in ~19.4 hours total compute time.

**1. Partially Frozen — Previous Baseline (`512×512`)**
![Optuna Partially Frozen Study - Previous Baseline (512x512)](images/Optuna_Partially_Frozen.png)

**2. Partially Frozen — New Augmentation & `512×1024`**
![Optuna Partially Frozen Study - New Augmentation & 512x1024](images/Optuna_Partially_Frozen_newAugmen_512x1024.png)

**3. Partially Frozen + Full-Resolution (`1:1`) Skip Connection — New Augmentation & `512×1024`**
![Optuna Partially Frozen + Full-Res Skip Study - New Augmentation & 512x1024](images/Optuna_Partially_Frozen_newAugmen_512x1024_fullResSkip.png)


</br>

## :mag_right: Results and Discussion <a id="results-and-discussion"></a>

### Model Performance

The best U-Net + ResNet34 + Full-Resolution Skip configuration — combining the **32-channel `1:1` skip connection**, partial encoder unfreezing (`layer3` & `layer4`), `512×1024` training crops, multi-scale & environmental augmentations, and full-resolution (`1024×2048`) validation — was discovered via Optuna (Trial #33, epoch 76: `grad_accum=1`, `warmup_epochs=5`, `unfreeze_epoch=10`, `enc_learning_rate=1e-4`, `dec_learning_rate=5e-4`, `dropout_prob=0.2`, `weight_dice=0.8`), achieving a validation **mean IoU of 0.7205** (**+1.25 points** over the `0.7080` no-skip model and **+9.26 points** over the `512×512` baseline) across all 19 Cityscapes classes.

Crucially, restoring native `1:1` spatial features delivered the project's highest boundary precision and strongest safety-critical performance:
- **Boundary mIoU (±5 px):** rose from `0.4663` → **`0.4868`** (**+2.05 points**; `road` boundary jumped `+6.59` pts from `0.4528` → `0.5187`).
- **12 Driving-Critical Classes** (`road`, `sidewalk`, `pole`, `traffic light`, `traffic sign`, `person`, `rider`, `bicycle`, `motorcycle`, `car`, `truck`, `bus`): **`0.7310` mIoU** (`+1.32` pts over `0.7178` without skip) and **`0.5141` Boundary mIoU** (`+2.14` pts over `0.4927`).

The table below compares the per-class Intersection over Union (IoU) on the full 500-image Cityscapes validation set across all three milestones:

| Class | Baseline (`512×512`) | Partial Unfreeze (`512×1024`) | **+ Full-Res Skip (`512×1024`)** | **Gain vs Partial** | Frequency |
|---|---|---|---|---|---|
| **Global mIoU** | **0.6279** | **0.7080** | **0.7205** | **+0.0125** | |
| Road | 0.9485 | 0.9620 | **0.9684** | +0.0064 | 37.65% |
| Sidewalk | 0.6915 | 0.7625 | **0.7885** | **+0.0260** | 5.41% |
| Building | 0.8710 | 0.8966 | **0.9028** | +0.0062 | 21.92% |
| Wall | 0.3513 | 0.4869 | **0.4950** | +0.0081 | 0.73% |
| Fence | 0.3935 | 0.5165 | **0.5484** | **+0.0319** | 0.82% |
| Pole | 0.5158 | 0.5525 | **0.5842** | **+0.0317** | 1.48% |
| Traffic Light | 0.5912 | 0.6331 | **0.6551** | **+0.0220** | 0.20% |
| Traffic Sign | 0.6995 | 0.7313 | **0.7510** | **+0.0197** | 0.67% |
| Vegetation | 0.8898 | 0.9025 | **0.9056** | +0.0031 | 17.32% |
| Terrain | 0.4914 | 0.5625 | **0.5866** | **+0.0241** | 0.83% |
| Sky | 0.9006 | 0.9044 | **0.9251** | **+0.0207** | 3.35% |
| Person | 0.7381 | 0.7722 | **0.7809** | +0.0087 | 1.30% |
| Rider | 0.5230 | 0.5890 | **0.6090** | **+0.0200** | 0.22% |
| Car | 0.8992 | 0.9264 | **0.9278** | +0.0014 | 6.51% |
| Truck | 0.3254 | **0.5936** | 0.5883 | -0.0053 | 0.30% |
| Bus | 0.5785 | 0.7807 | **0.7897** | +0.0090 | 0.39% |
| Train | 0.3367 | **0.5691** | 0.5532 | -0.0159 | 0.11% |
| Motorcycle | 0.4719 | **0.5859** | 0.5857 | -0.0002 | 0.08% |
| Bicycle | 0.7127 | 0.7246 | **0.7433** | **+0.0187** | 0.71% |

> **Per-class highlights:** Adding the `1:1` full-resolution skip improves **16 out of 19 classes** over the no-skip model (with `motorcycle` essentially tied at `-0.0002`, and **19/19** over the `512×512` baseline), with standout gains on fine structures and small safety-critical objects: `fence` (+3.19 pts), `pole` (+3.17 pts), `sidewalk` (+2.60 pts), `terrain` (+2.41 pts), `traffic light` (+2.20 pts), `sky` (+2.07 pts), `rider` (+2.00 pts), `traffic sign` (+1.97 pts), and `bicycle` (+1.87 pts).

</br>

Below are examples of the model's predictions on 3 randomly selected images from the validation dataset:

![Prediction Examples](images/output_example.png)

As seen in the examples above, the model generally performs very well but occasionally struggles with predicting sharp borders between different classes and can produce minor visual artifacts.

### ONNX and TensorRT Deployment

For real-world deployment, a self-contained **wrapper module** is designed that bakes the ImageNet normalization and `argmax` class decoding directly into the computational graph. The model is then exported to **ONNX** (opset 21, FP16 precision, dynamic batch axis) and accelerated through the **TensorRT Execution Provider** with engine caching for instant cold-start loading.

**Inference Benchmarks (RTX 3080 Ti — 1024×2048 images):**

| Metric | Value |
|---|---|
| Average time per frame | 9.85 ms *(9.97 ms pure evaluation)* |
| Median time per frame | 9.77 ms |
| Throughput | **101.5 FPS** *(100.3 FPS pure evaluation)* |

This TensorRT conversion yielded a massive acceleration suitable for real-time video feeds, adding only ~1.2 ms per frame for the 32-channel full-resolution skip block while remaining well above **100 FPS** at full Cityscapes resolution. Crucially, the validation mIoU matches the native PyTorch baseline (**0.7205** vs **0.7205**) with zero performance loss. This was achieved by converting the model weights to FP16 (`model.half()`) prior to the ONNX export, which also significantly boosts inference speed by maximizing hardware-level half-precision acceleration on the GPU.


### Ongoing Work

With both **Full Encoder Unfreezing** (explored on `Test-Full-Unfreeze-Model`, reaching `0.7287` mIoU with strong large-vehicle/structural gains) and the **Full-Resolution (`1:1`) Skip Connection** (this branch, reaching `0.7205` mIoU, `0.4868` Boundary mIoU, and `0.7310` mIoU on driving-critical classes) validated independently, the natural next step is:

1. **Combining Full Encoder Unfreezing + Full-Resolution (`1:1`) Skip Connection**: Merging both complementary improvements (using a 16-channel skip or `Up5` gradient checkpointing to stay comfortably within 12 GB VRAM) to unite the semantic gains on vehicles and structures with the sharp boundaries and small-object accuracy of the `1:1` skip.

</br>

## :bulb: Conclusion <a id="conclusion"></a>

This project demonstrates a complete, production-grade pipeline for semantic segmentation tailored for autonomous driving scenarios:

1. **Architecture Design** — Systematic progression from a custom U-Net baseline (~0.20 mIoU) to a Transfer Learning approach with ResNet34, multi-scale `512×1024` training, gradual unfreezing, and a 32-channel full-resolution (`1:1`) skip connection, achieving a **3.6× improvement in mIoU (0.7205)** and **0.4868 Boundary mIoU**.
2. **Training Engineering** — Extensive use of `bf16-mixed` precision, `torch.compile`, channels-last memory, full-resolution validation, `expandable_segments`, and cuDNN auto-tuning to maximize GPU utilization and stability.
3. **Hyperparameter Optimization** — Rigorous Bayesian search with Optuna (TPE + ASHA) across **35-trial studies**, covering multiple hyperparameter dimensions simultaneously.
4. **Real-Time Deployment** — ONNX export with TensorRT acceleration delivering **100+ FPS** at full Cityscapes resolution, meeting the strict latency requirements of autonomous driving systems.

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
