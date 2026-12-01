**English** | [繁體中文](../zh-TW/09_部署到iMX95_規劃.md)

# Lesson 9 Plan: Deploy the Mini GPT to the FRDM i.MX95

> This is a **plan**, not a lesson. After you finish Lesson 7 (or Lesson 8; the two tracks can run in parallel) and the board is ready, turn each stage of this plan into a full lesson.
> For tool versions and command details, go by the BSP version on the board at that time. This plan only sets the direction and the order.

## Goal

Move the addition model trained in Lesson 5 (`out/add.pt`, about 800K parameters, about 3.2 MB in float32) onto the FRDM i.MX95. Run it four ways, in order: **CPU → quantization → NPU → GPU**. Measure the speed, size, and accuracy of each, and end with a comparison table.

What you learn:

| Topic | Stage |
|---|---|
| The difference between training and inference; which operations inference needs | Stage 1 |
| Model formats: the PyTorch → ONNX → TFLite conversion chain, and the static / dynamic shape problem | Stages 1, 2 |
| Writing Transformer inference from scratch in C, and understanding memory layout and every op | Stage 1 |
| Quantization: what float32 → int8 does, and what it gives up | Stage 2 |
| NPU limits: which ops it accepts, which fall back to the CPU, how to read the partition report | Stage 3 |
| GPU delegate: OpenCL, first-run compile latency | Stage 4 |
| How to measure latency and throughput fairly | Stage 5 |

## Hardware and software background (found by research; recheck versions when writing the lessons)

- **i.MX 95**: 6 × Cortex-A55, Arm Mali G310 GPU, eIQ Neutron NPU (Neutron-S).
- **NPU**: optimized for **quantized CNNs**, int8 symmetric weights, 8/16-bit activations. The model must first be converted offline on a PC with `neutron-converter`. Supported ops are replaced with `neutronOp` nodes. Unsupported ops fall back to the A55 automatically.
- **GPU**: the TFLite GPU delegate uses OpenCL, and NXP's eIQ user guide lists i.MX 95 as supported. The first run has a graph compile delay, which you must exclude when measuring.
- **eIQ software stack** (Yocto `meta-imx-ml`): TensorFlow Lite (the docs say 2.19.0), ONNX Runtime, Neutron delegate, GPU delegate. Each BSP release is different (the docs mention `lf-6.6.23_2.0.0` and `lf-6.12.49_2.2.0`), so **check the version on the board first**.

⚠️ **The biggest unknown**: Neutron is designed for CNNs. The softmax, LayerNorm, GELU, and attention's batched matmul in a Transformer may not run on the NPU. This is not a problem. It is one of the main points of Lesson 9: **measure how many ops actually run on the NPU and how many fall back**, then try changing the model structure to raise that share.

## Stage 0: Preparation

- [ ] Flash the board with a Linux image that includes eIQ (Yocto's `imx-image-full` has `meta-imx-ml`)
- [ ] On the board, confirm: the BSP version; whether `python3 -c "import tflite_runtime"` or `tensorflow.lite` works; whether `onnxruntime` is there; whether the OpenCL device is visible (`clinfo`); the NPU device node
- [ ] On the PC, prepare: the Yocto SDK (cross toolchain, for the C program in Stage 1), and the eIQ Toolkit or `neutron-converter`
- [ ] Get `out/add.pt`, `data/add.txt`, and the test questions from `quiz_add.py` ready as the benchmark

## Stage 1: CPU (Cortex-A55)

### 1a. Run float32 with ONNX Runtime

1. On the PC, export the forward of `model.py` with `torch.onnx.export` (set the T dimension of the input `idx` as a dynamic axis).
2. Write a `generate_onnx.py`: do the autoregressive loop + greedy sampling yourself, calling ONNX Runtime at each step.
3. Run 200 addition problems on the board, and record: accuracy (should match the PC, around 87%) and latency per token.

The point of this step is to **get a correct baseline first**. Every later optimization is compared against it.

### 1b. Hand-write inference in C (the most valuable part of this lesson)

1. On the PC, dump the checkpoint's weights into a binary file (a header with the config, followed by each layer's float32 arrays in order).
2. Write about 300 to 400 lines of C: read the weights → embedding lookup → N layers (LayerNorm, QKV matmul, causal attention, softmax, projection, MLP + GELU) → final LayerNorm + head → greedy pick of the next token. No external dependencies, only `<math.h>`. You can follow the structure of Karpathy's `llama2.c`.
3. Check against PyTorch output on the PC: for the same prompt, the logits at every position should differ by less than 1e-4.
4. Cross-compile with the Yocto SDK, run it on the A55, and compare its speed with 1a.
5. Advanced: add a KV cache (mentioned in Lesson 6), and measure how much it lowers the latency per token.

Once you write this, you will really know where every FLOP goes during inference. That is the basis for understanding the NPU/GPU reports later.

## Stage 2: Quantization (float32 → int8)

1. **Conversion chain**: PyTorch → ONNX → TFLite (with `onnx2tf`, or convert straight from PyTorch with Google's `ai-edge-torch`). TFLite needs a **static shape**, so fix T to `block_size`, pad the input on the right, and read only the logits at the last valid position.
2. First convert to a float32 TFLite model, run it on the board's CPU (XNNPACK), and confirm the accuracy does not drop.
3. **Post-training quantization**: take a few hundred examples from `data/add.txt` as the representative dataset, and do full-integer int8 quantization (Neutron needs symmetric int8 weights, so pass the matching flag during conversion).
4. Measure: model size (expected 3.2 MB → about 0.8 MB), int8 vs float32 speed on the CPU, and how much accuracy drops.
5. Advanced: in the C program from 1b, implement int8 weights + per-channel scale yourself, to get a hands-on feel for the quantization math.

## Stage 3: NPU (eIQ Neutron)

1. On the PC, use `neutron-converter` to convert the int8 TFLite model from Stage 2 into a Neutron version. **Read the conversion report carefully**: how many ops went to the NPU, which stayed on the CPU, and why.
2. On the board, run it with the Neutron delegate, and measure latency and accuracy.
3. Analysis: using the C program from 1b as a reference, work out what share of the total compute the fallback ops take, and estimate how much the NPU could speed things up in theory.
4. **Experiment**: change the model to be more "NPU friendly" and retrain (on the PC, a few minutes). For example, replace GELU with ReLU, shrink block_size, remove dropout. Compare whether the delegation share and the speed improve.
5. A possible conclusion of this stage is "this kind of small Transformer is not faster on Neutron than on the CPU". That is also a valid conclusion. Write down why.

## Stage 4: GPU (Mali G310)

1. Run the float32 or float16 version with the TFLite GPU delegate (OpenCL).
2. When measuring latency, **exclude the first inference** (graph compile), then run 200 times and take the median.
3. Compare with the CPU and NPU. Expectation: for a model this small, the overhead of moving data to the GPU may cost more than the compute itself. Look at the actual numbers.

## Stage 5: Comparison and conclusions

The final output is a table:

| Method | Precision | Model size | Latency per token | tokens/s | Addition accuracy | Notes |
|---|---|---|---|---|---|---|
| ONNX Runtime, CPU | fp32 | | | | | Baseline |
| Hand-written C, CPU | fp32 | | | | | |
| Hand-written C + KV cache | fp32 | | | | | |
| TFLite XNNPACK, CPU | int8 | | | | | |
| TFLite + Neutron, NPU | int8 | | | | | Delegated share __% |
| TFLite + GPU delegate | fp16 | | | | | First run excluded |

Plus a short written answer to: **for this SoC, what kind of model suits the NPU, and what kind should stay on the CPU?** This answer is directly useful for real edge AI work later.

## Time estimates

These are estimates, not measurements.

| Stage | Roughly |
|---|---|
| 0 Preparation | Half a day (mostly flashing the image and installing the SDK) |
| 1a ONNX | Half a day |
| 1b C inference | 2 to 3 days; the most time-consuming and most worthwhile part of this lesson |
| 2 Quantization | 1 day |
| 3 NPU | 1 to 2 days, depending on how smoothly the conversion goes |
| 4 GPU | Half a day |
| 5 Comparison | Half a day |

## To confirm before writing the full lessons

- [ ] The board's BSP version and the matching eIQ / TFLite / ONNX Runtime versions
- [ ] How to get that version of `neutron-converter`, and its list of supported ops
- [ ] The smoothest PyTorch → TFLite conversion path at that time (`ai-edge-torch` or `onnx2tf`)
- [ ] The package name of the GPU delegate in that Linux BSP release

## References

- [NXP i.MX Machine Learning User's Guide](https://nxp.com/docs/en/user-guide/IMX-MACHINE-LEARNING-UG.pdf)
- [NXP UG10166: eIQ user guide](https://www.nxp.com/docs/en/user-guide/UG10166.pdf)
- [RidgeRun: eIQ Neutron NPU overview](https://developer.ridgerun.com/wiki/index.php/NXP_i.MX95_Technical_Guide/eIQ_Neutron_NPU_overview)
- [NXP community: Issues with Using Neutron Delegate on i.MX95](https://community.nxp.com/t5/i-MX-Processors/Issues-with-Using-Neutron-Delegate-on-i-MX95/m-p/2083989)
- [Toradex community: Building ML software with Verdin iMX95](https://community.toradex.com/t/building-machine-learning-software-with-verdin-imx95/29139)
- Karpathy `llama2.c`: a reference for Transformer inference in pure C

Further reading: Part II of the Harvard CS2680 schedule covers intro to GPUs, batching, speculative decoding, KV-cache, pruning and quantization, and more, with reading links for each session (<https://cs2680.com/>). That course has no recordings, so it works only as a reading list.

[← Back to index](00_index.md)
