# Compilation and inference

`make build` runs the [MLIR compiler](compiler.md) and builds the Arm XRT
runner in `build/kv260/`. The [host tools](../scripts/npu/host.py) extract
the input quantizer and detection tables from the same ONNX model.
Rebuild after changing the host code or weights. The detector uses FLNT v1 firmware.

| File | Purpose |
| --- | --- |
| `program.flint` | Commands, I/O descriptors and packed model parameters |
| `npu_runner` | Arm executable linked against the board's XRT version |
| `detector.bin` | RGB, probability and box-size tables, labels and optional Arm projections |
| `camera.py` | Live OpenCV window on the KV260 desktop |
| `quantize.onnx`, `decode.onnx`, `reference.onnx` | Independent dense verification on the Mac |
| `commands.txt`, `plan.json`, `traffic.csv` | Instruction listing, placement and logical requests |

To reproduce the INT8 weights, use the bundled FP16 weights, the scales
in the INT8 graph and the [COCO128 images](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip).
Calibration samples 16 images without labels and needs no firmware build.

```sh
.venv/bin/python -m scripts.yolo.calibrate coco128/images/train2017 build/calibrated.onnx
```

## Run the detector

`make run IMAGE=photo.jpg` unpacks the image to original RGB pixels on the
Mac. On the KV260, the [Arm detector](../driver/Detector.cpp) letterboxes
to 640×640 unless a fixed size is selected, quantizes to INT8 and launches CU 1.
By default the FPGA writes three dense heads. At 640×640 the CPU scans
25,200 objectness scores in the synchronized XRT buffer and skips
candidates whose best possible score is below 0.25.
It applies class-wise NMS at IoU 0.45 and returns boxes in original pixels.
Equal scores within a class favor the later anchor in model order.

For a 16:9 camera, try `make run-local IMAGE=frame.jpg SIM_ARGS='--shape 640x384'`.
Use `make build SIM_ARGS='--shape 640x384'` to rebuild the program and Arm
runner for that size on the same firmware. This removes 40% of the MACs
and leaves 15,120 anchors. For 4:3 use `640x512`. Portrait equivalents are
`384x640` and `512x640`. Choose one size per stream. A mismatched shape
can shrink image detail, and even changing padding can affect detections.

To run directly on the KV260, copy the first three files above and an
8-bit RGB PPM (P6, LF header, no comments). Use the installed SRAM size
and CU count from `build-info`. For a 256 KiB, single-CU image, run

```sh
./npu_runner /lib/firmware/xilinx/flint/flint.xclbin program.flint frame.ppm 256 1 run detector.bin
```

`make run-local` uses the same CPU code and native kernel with mock XRT.
Both Make targets save the program, `run.log` and `detections.svg` in the
printed `build/run.*/` directory. The Mac draws confidence labels and boxes
over the original RGB pixels after the runner finishes.

### Live camera

Connect the camera and monitor to the KV260. After `make build`, copy
`camera.py`, `npu_runner`, `program.flint` and `detector.bin` from
`build/kv260/` into one directory on the board. With FLNT v1 firmware
active, open a terminal in that directory on the KV260 desktop and run

```sh
sudo apt install python3-opencv
python3 camera.py
```

Press **C** for CPU-only inference or **F** for CPU + FPGA (the default).
**Q** or **Esc** exits. Use `python3 camera.py 1` for the second camera.
Both modes use the same model, loaded once. The window shows each new
camera frame with the latest completed boxes. Boxes can trail moving
objects, especially in CPU mode. Switching clears them immediately.

Only one inference runs at a time. When it finishes, the runner gets a
fresh frame. The header shows detection updates per second and milliseconds
from encoding the input to receiving the boxes. The preview has its own
frame rate. No frames are saved or sent over SSH.

### Compare CPU and FPGA detection

After `make build`, run `make compare IMAGE=photo.jpg WARMUP=1 RUNS=3` on
the same firmware. `make compare-local` checks the two paths on the Mac with
simulated XRT. Only a board run reports hardware speedup.
Open `comparison.html` from the printed run directory to toggle the boxes
and compare per-stage times and FPS. The page includes the image and works
offline.

The baseline runs the same INT8 program in ordinary memory with direct
single-threaded C++ convolution and normal compiler optimization. Each pair
alternates which path goes first. Both timers include reading the RGB PPM,
resizing, quantization, inference, box decoding and class-wise suppression.
FPGA inference includes XRT synchronization. Setup, SSH and byte-for-byte
checks of outputs and final boxes are outside the timers. Speedup divides
mean CPU frame time by mean accelerated frame time.

### Compare a video

```sh
make video-local VIDEO=clip.mp4
make build
make video VIDEO=clip.mp4 RUNS=30 PERIOD_MS=200
```

In the printed run directory, open `cpu.mp4` and either `fpga.mp4` (board)
or `simulation.mp4` (local). Start both videos together or seek to the
same timestamp in each. Both silent videos start blank and show each boxed
frame at its measured completion time. Both local runs use the Mac CPU.

The bundled FFmpeg samples up to 30 frames by default, one every 200 ms
(5 FPS), and limits the longest side to 960 pixels. Use a short, self-contained
clip since both passes read the same staged RGB files. Video decoding and
SSH finish before timing.
After one warm-up each, the CPU baseline and double-buffered pipeline run
separately with identical arrival times. Every frame stays in order. The
runner checks that all final detections match before encoding the videos.

### Conditional detection on the Arm CPU

`make run-local SIM_ARGS='--arm-heads'` moves the last three 1×1 convolutions
to the host. At 640×640 the FPGA returns 716,800 bytes of features in place of
2,142,000 head bytes. The CPU computes objectness first and evaluates
classes only where a detection is possible. It computes box coordinates
only for scores above or equal to the threshold.

Use the same flag with `make run`, `make stream` or `make probe`. The probe
checks the features and independently reconstructs all predictions with
ONNX Runtime. For direct board use, build with `make build SIM_ARGS='--arm-heads'`
and keep its program and detector tables together. No firmware change is needed.
`make profile-suite` keeps the compiled projection mode when varying tile height.
Its timings end at FPGA readback. Use `make stream` to include CPU detection.

The CPU reads the whole feature tensor. In a [30-frame KV260 replay](https://github.com/YutongZhuu/FLINT/pull/36#issuecomment-8002630245)
with `--order chain --policy reuse`, ordered throughput rose from 5.981 to
6.267 FPS and CPU decode grew from 3.879 to 9.621 ms. That run used the
earlier model at `2569961` and the 200 MHz firmware. Dense heads remain the default.

## Replay RGB frames

```sh
make stream-local RUNS=4
make stream FRAMES=photos PERIOD_MS=250
make stream RUNS=30 PERIOD_MS=0
```

The runner uploads the program once and warms CU 1. It replays the same
inputs serially and then overlaps preparation and decoding with inference
using two alternating XRT arenas. Both paths synchronize all three output
tensors. Each delivered result must match the serial labels, scores and boxes
exactly. The stream log includes source indices, frame IDs and all drops.

`FRAMES` selects a directory in filename order. By default each image runs
once. Set `RUNS` to limit or cycle the sequence. Without a directory the
demo cycles the sample, its mirror and a 90° rotation for ten frames.

`PERIOD_MS` defaults to 200. Zero requests frames on demand. A positive
period adds a latest-frame pass. When the fastest batch spans two or
more periods, the CPU delays the next resize for a newer frame. This
can leave the FPGA briefly idle. The CPU refreshes once if the prepared
frame still waits a full period. `FLINT_STREAM` reports delivered FPS,
arrival-to-box p50/p95, mean stage times, maximum waiting backlog,
resizes including discarded work and process CPU use (100% per core).
Timing starts with staged RGB files on the runner and excludes SSH,
setup and warmup. `FLINT_IO` lists logical sync sizes. Physical DDR
traffic and energy require separate measurements.

On the [KV260 with one 200 MHz CU](https://github.com/YutongZhuu/FLINT/pull/30#issuecomment-7985521150),
ordered replay raised unpaced throughput from 3.282 to 4.531 FPS, with
p95 age rising from 305 to 439 ms. At 4 FPS it delivered all 30 frames
with 321 ms p95 age. At 5 FPS, latest dropped 3 frames and reduced p95
age from 819 ms (ordered) to 420 ms.

## Verify dense results

`make probe` checks the image and its inverse against the simulator and
ONNX Runtime. Probe, benchmark and profile runs retain `input.bin` (FP32),
`images.i8`, `heads.i8` and `output.bin` (decoded FP32 predictions). The
probe also saves `inverse.bin`. For a probe of the saved build, substitute
the printed run directory for `DIR` to check the first frame again.

```sh
.venv/bin/python tests/compare_onnx_output.py build/kv260/reference.onnx \
  DIR/input.bin DIR/output.bin --max-abs 0 --min-detection-iou 0.999
```
