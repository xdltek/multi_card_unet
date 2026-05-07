![XDL Logo](doc/logo/logo_color_horizontal.png)

# NGS UNet C++ Inference Demo

`ngs_unet` is a self-contained C++ RPP runtime demo for the simulated NGS sequencing workflow. It loads four fluorescence channel images for each cycle, uses `unet_cluster.onnx` to find where DNA clusters are located, then uses `base_cnn.onnx` to decide which base (`A/C/G/T`) each detected cluster represents. The demo supports multiple RPP cards by distributing cycle requests across one worker thread per active device.

The main outputs are:

- `final_demo_result/cycle_XXX_mask.png`
- `final_demo_result/cycle_XXX_overlay.png`
- `final_demo_result/clusters_result.txt`
- `final_demo_result/basecall_result.txt`
- `final_demo_result/performance_result.txt`

## Model Roles

The two models answer different questions in the NGS pipeline:

| Model | Input | Output | Role |
| --- | --- | --- | --- |
| `unet_cluster.onnx` | Full 4-channel cycle image, shaped like `[4,128,128]` | A probability mask, shaped like `[1,128,128]` | Finds cluster positions. It answers: "where are the DNA clusters?" |
| `base_cnn.onnx` | One 24x24 patch cropped around a detected cluster, shaped like `[4,24,24]` | Four scores for `A/C/G/T` | Classifies the base at that cluster. It answers: "which base is this cluster?" |

So the UNet model does not call bases by itself. It only creates the cluster mask and cluster centers. The CNN model runs after that, one cluster patch at a time, and turns each detected cluster into an `A`, `C`, `G`, or `T` label.

Terminology used in this README and in `performance_result.txt`:

| Name | Means |
| --- | --- |
| Cluster model | `unet_cluster.onnx`, the UNet segmentation model. |
| CNN model | `base_cnn.onnx`, the base-calling classifier. |
| `cluster_inference_ms` | UNet inference time for cluster detection. |
| `cnn_inference_ms` | CNN inference time for A/C/G/T base calling. |

## Runtime Context

This demo uses RPP as the inference runtime. In this codebase, RPP is a proprietary compute card / accelerator runtime. The host C++ process runs on the CPU, builds an RPP engine from ONNX, copies input tensors to the card, executes inference, and copies output tensors back for OpenCV postprocessing.

Runtime concepts used by this demo:

| Term | Meaning in this demo |
| --- | --- |
| Host | CPU memory owned by the C++ process. |
| Device | RPP card memory managed by `RppBufferManager`. |
| Engine | Compiled RPP model created by `buildEngineWithConfig`. |
| Context | Reusable execution state created by `createExecutionContext`. |

Important APIs used in the wrapper:

| API | Purpose |
| --- | --- |
| `createInferBuilder` | Create the RPP builder. |
| `createNetwork` | Allocate the network definition. |
| `createBuilderConfig` | Configure precision and workspace. |
| `createParser` / `onnx_parser` | Parse ONNX into the RPP network. |
| `buildEngineWithConfig` | Compile the model into an executable engine. |
| `RppBufferManager` | Allocate host/device buffers for model bindings. |
| `copyInputToDevice` | Copy preprocessed host tensor data to device memory. |
| `execute` | Run inference on the RPP card. |
| `copyOutputToHost` | Copy device output back to host memory. |

## Project Structure

```text
ngs_unet/
|-- 3rd_party/argparse/
|-- common/
|-- doc/logo/
|-- models/
|   |-- base_cnn.onnx
|   |-- base_cnn.onnx.data
|   |-- unet_cluster.onnx
|   `-- unet_cluster.onnx.data
|-- ngs_unet/
|   |-- main.cpp
|   |-- unet.cpp
|   `-- unet.h
|-- sequencing_pipeline/
|   |-- img_000_chA.png
|   |-- img_000_chC.png
|   |-- img_000_chG.png
|   |-- img_000_chT.png
|   `-- ...
|-- CMakeLists.txt
`-- README.md
```

## Workflow

High-level phases:

1. Parse CLI options and resolve the bundled model/data paths.
2. Resolve `--device-list` or `--device-count` against the available RPP cards.
3. Build a balanced round-robin dispatch plan where each sequencing cycle is one request.
4. Start one worker thread per active device and bind it with `rtSetDevice`.
5. Each worker builds and warms its own UNet and CNN runtime contexts on that device.
6. For each assigned sequencing cycle, load four grayscale channel images in A/C/G/T order.
7. Normalize channels to float and pack `[4,H,W]` NCHW input for UNet.
8. Run UNet inference, threshold the probability plane, and find connected components.
9. Crop a 24x24 four-channel patch around each valid cluster center.
10. Run CNN inference on each patch and map argmax logits to `A/C/G/T`.
11. Save the binary mask, colored overlay, cluster metadata, final base-call sequence, and per-device performance.

Diagram workflow:

```text
+--------------------+
| ngs_unet_demo CLI  |
+----------+---------+
           |
           v
+-------------------------+
| Resolve models/data     |
| Resolve RPP devices     |
+----------+--------------+
           |
           v
+-------------------------------+
| Build round-robin cycle plan  |
+----------+--------------------+
           |
           v
  +-----------------------------+
  | worker per device           |
  | - rtSetDevice               |
  | - build/warm UNet + CNN     |
  +-------------+---------------+
                |
                v
+-------------------------------+
| Load cycle channel images     |
| chA, chC, chG, chT            |
+----------+--------------------+
           |
           v
+-------------------------------+
| UNet inference                |
| copyInputToDevice -> execute  |
| copyOutputToHost              |
+----------+--------------------+
           |
           v
+-------------------------------+
| Threshold mask and find       |
| connected component centers   |
+----------+--------------------+
           |
           v
+-------------------------------+
| CNN patch inference per       |
| cluster center                |
+----------+--------------------+
           |
           v
+-------------------------------+
| Save mask, overlay, clusters, |
| basecall, and performance     |
+-------------------------------+
```

## Function Summary

| Phase | Function | Purpose |
| --- | --- | --- |
| Path setup | `resolve_existing_path` | Find model/data paths from build or source directories. |
| Cycle loading | `load_4_channels` | Load A/C/G/T images, resize, normalize, and pack UNet input. |
| UNet postprocess | `threshold_unet_output` | Convert UNet probability output into a binary mask. |
| Cluster detection | `get_cluster_centers` | Convert mask components into DNA cluster centers. |
| CNN input | `build_patch_tensor` | Crop and pack a four-channel patch around one cluster. |
| Base calling | `predict_base` / `call_cluster_bases` | Run CNN and convert logits into A/C/G/T calls. |
| Performance | `make_inference_timing` | Combine UNet cluster and CNN inference-only times. |
| Visualization | `save_inference_images` | Save mask PNG and colored A/C/G/T overlay PNG. |
| Runtime wrapper | `Unet::init_engine` | Build an RPP engine and allocate buffers. |
| Runtime wrapper | `Unet::infer` | Copy input, execute model, and copy output back. |
| Device discovery | `get_available_device_count` / `parse_device_list` | Resolve the active RPP cards. |
| Scheduling | `build_balanced_dispatch_plan` | Assign cycle requests across worker threads. |
| Multi-card worker | worker lambda in `main` | Bind a thread to one device, build/warm models, process assigned cycles, and collect stats. |

## Build

Required:

- CMake 3.10+
- C++17 compiler
- OpenCV with `core`, `imgproc`, and `imgcodecs`
- RppRT installed under `/usr/local/rpp`

Build commands:

```bash
cd ngs_unet
mkdir -p build
cd build
cmake ..
make -j$(nproc)
```

The executable is:

```bash
./ngs_unet_demo
```

## Run

Default run from `ngs_unet/build` uses the bundled models and bundled `sequencing_pipeline` data:

```bash
./ngs_unet_demo --cycles 100
```

By default, the demo uses all available RPP cards. To control placement explicitly:

```bash
./ngs_unet_demo -n 100 -d 4
./ngs_unet_demo --image-count 100 --device-list 0,2,3
```

Equivalent explicit command:

```bash
./ngs_unet_demo \
  --onnx models/unet_cluster.onnx \
  --cnn models/base_cnn.onnx \
  -i ../sequencing_pipeline \
  -j final_demo_result \
  -n 100
```

Useful options:

| Option | Description |
| --- | --- |
| `-o`, `--onnx` | Path to `unet_cluster.onnx`. |
| `--cnn` | Path to `base_cnn.onnx`. |
| `-i`, `--image-dir` | Directory with `img_XXX_chA.png`, `img_XXX_chC.png`, `img_XXX_chG.png`, `img_XXX_chT.png`. |
| `-j`, `--output-json`, `--output` | Output result directory. |
| `--start` | First cycle index. |
| `-n`, `--image-count`, `--cycles` | Number of cycle inference requests to run. |
| `--threshold` | UNet mask threshold, default `0.5`. |
| `--min-area` | Minimum connected-component area, default `3`. |
| `--loop` | Timed execute loop count for each UNet call and each CNN patch call. |
| `-d`, `--device-count` | RPP device count to use; `0` means all available devices. |
| `--device-list` | Comma-separated device ids, for example `0,1,3`. |
| `-v`, `--verbose` | Enable verbose RPP logging. |

## Output

For each cycle, the demo writes:

- `cycle_XXX_mask.png`: binary UNet mask.
- `cycle_XXX_overlay.png`: grayscale channel average plus red mask and colored base labels.
- `clusters_result.txt`: cluster count, called bases, coordinates, and CNN scores.
- `basecall_result.txt`: compact per-cycle sequence output.
- `performance_result.txt`: per-cycle model timing, worker/device placement, wall latency, and per-device summary.

The terminal output follows the same summary style as `multi_card_classification`: startup initialization progress, a run-configuration panel, worker ready/complete lines, a live inference progress bar, a performance dashboard, and a final saved-path line. Per-cycle timing lines are kept in `performance_result.txt` instead of being printed for every cycle.

```text
STARTUP
  init     [================] 4/4 workers | loading UNet/CNN engines + warmup | 2.1s elapsed | ready
==============================================================================
XDL MULTI-CARD NGS UNET // RUN CONFIG
NGS UNet/CNN inference across multiple devices with structured result capture
------------------------------------------------------------------------------
  UNet Model         : models/unet_cluster.onnx
  CNN Model          : models/base_cnn.onnx
  Image Root         : sequencing_pipeline
  Tensor Layout      : UNet [4, 128, 128] -> [1, 128, 128] | CNN [4, 24, 24] -> [4]
  Workload           : 100 requested / 100 prepared / 100 cycle requests / 400 channel images
  Loop Count         : 1000 timed executes per model call
  Devices            : 0,1,2,3 (4 active)
  Dispatch           : balanced round-robin
  Result Directory   : final_demo_result
==============================================================================
[worker 00 | device 00] ready | assigned 25 cycles / 100 channel images
PROGRESS
  progress [================] 100/100 cyc | 400/400 imgs | 100.0% | 500.271 cyc/s | 0.2s elapsed | done | loop=1000
[worker 00 | device 00] complete
==============================================================================
PERFORMANCE DASHBOARD
High-signal run summary with aggregate throughput, latency, and device-level distribution
------------------------------------------------------------------------------
  [THROUGHPUT]     500.271 cyc/s   100 completed cycles (400 channel images) across 4 devices
  [LOOP COUNT]     1000   timed executes per UNet call and per CNN patch call
  [LATENCY]        21.532 ms   average per cycle request
  [UNET]           0.412 ms   average per UNet execute, measured with loop=1000
  [CNN/PATCH]      0.186 ms   average per CNN patch execute across 4000 base calls
  [CNN/CYCLE]      7.433 ms   average sum of CNN patch execute averages per cycle
  [MODEL TIME]     7.845 ms   average UNet + CNN inference time
  [WALL CLOCK]     199 ms   0.200 s end-to-end

DEVICE BREAKDOWN
  card worker util           cyc  imgs  calls   cyc/s   lat_ms    unet cnn_patch cnn_cyc    model elapsed_s
     0      0 [============] 25    100   1000  125.000  20.000   0.400     0.185   7.400    7.800     0.200
==============================================================================
Result directory saved -> final_demo_result
```

In the device table, `card` is the physical RPP device id passed to `rtSetDevice`, while `worker` is the demo's logical thread index. They are identical for the default sequential placement (`0,1,2,...`) and differ when `--device-list` selects non-sequential cards.

`performance_result.txt` reports per-cycle model inference time, worker/device placement, wall latency, and a final per-device summary:

```text
Cycle 000 | worker=0 | device=0 | cluster_inference_ms=0.371 | cnn_inference_ms=8.125 | total_inference_ms=8.496 | wall_latency_ms=10.402
Summary | wall_clock_ms=1834 | wall_clock_sec=1.834 | aggregate_cycles_per_sec=54.526
Device 0 | worker=0 | cycles=25 | channel_images=100 | base_calls=1000 | elapsed_sec=1.821 | cycles_per_sec=13.729 | avg_wall_latency_ms=72.840 | avg_unet_ms=0.371 | avg_cnn_sum_ms=8.125 | avg_cnn_patch_ms=0.203 | avg_model_ms=8.496
```

Timing fields:

| Field | Meaning |
| --- | --- |
| `cluster_inference_ms` | UNet cluster model inference time only. |
| `cnn_inference_ms` | Sum of CNN inference time for all called cluster patches in that cycle. |
| `total_inference_ms` | `cluster_inference_ms + cnn_inference_ms`. |

`--loop` controls timed execute loops inside both model wrappers. For example, `--loop 1000` runs 1000 timed executes for each UNet cycle inference and 1000 timed executes for each CNN patch inference, then reports the average per execute. Wall-clock latency includes the time spent running those loops.

The model timing fields exclude image loading, channel normalization, thresholding, connected components, patch cropping, overlay drawing, text formatting, and file writing.

Overlay base colors:

| Base | Color |
| --- | --- |
| `A` | Green |
| `C` | Cyan |
| `G` | Yellow |
| `T` | Magenta |

Example one-cycle smoke test:

```bash
cd ngs_unet/build
./ngs_unet_demo --cycles 1 --output smoke_basecall_result
cat smoke_basecall_result/basecall_result.txt
```
