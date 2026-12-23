"""Run beside the FLINT Arm executable in the KV260 desktop session."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess


def command(bundle, firmware):
    _, abi, kib, cus = (firmware / "build-info").read_text().split()
    if abi != "npu-v1" or kib not in ("256", "512") or cus not in ("1", "2"):
        raise ValueError("expected FLNT v1 firmware")
    return [bundle / "npu_runner", firmware / "flint.xclbin", bundle / "program.flint",
            "-", kib, cus, "camera", bundle / "detector.bin"]


def detect(cv, runner, frame):
    # OpenCV converts the camera's BGR pixels to the runner's P6 RGB input.
    ok, pixels = cv.imencode(".ppm", frame)
    if not ok:
        raise RuntimeError("cannot encode camera frame")
    runner.stdin.write(pixels)
    runner.stdin.flush()
    header = re.fullmatch(rb"FLINT_DETECTIONS count=(\d+)\n", runner.stdout.readline())
    if not header:
        raise RuntimeError("missing camera response")
    for _ in range(int(header[1])):
        row, _, coords = runner.stdout.readline().rpartition(b" box_xyxy=")
        if not row.startswith(b"FLINT_DETECTION ") or not coords.endswith(b"\n"):
            raise RuntimeError("incomplete camera response")
        x, y, right, bottom = (round(float(v)) for v in coords.split(b","))
        cv.rectangle(frame, (x, y), (right, bottom), (206, 243, 72), 2)
    return frame


def show(cv, device, args):
    camera = cv.VideoCapture(device)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"cannot open camera {device}")
        cv.namedWindow("FLINT")
        env = os.environ.copy()
        env.pop("XCL_EMULATION_MODE", None)
        env.pop("XRT_INI_PATH", None)
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as runner, \
                ThreadPoolExecutor(max_workers=1) as worker:
            pending = None
            while True:
                if pending is not None and pending.done():
                    cv.imshow("FLINT", pending.result())
                    pending = None
                if (cv.waitKey(1) in (27, ord("q"), ord("Q")) or
                        cv.getWindowProperty("FLINT", cv.WND_PROP_VISIBLE) < 1):
                    break
                # Drain the camera while inference runs. Only decode the newest frame.
                if not camera.grab():
                    raise RuntimeError("camera stopped delivering frames")
                if pending is None:
                    ok, frame = camera.retrieve()
                    if not ok:
                        raise RuntimeError("cannot retrieve camera frame")
                    pending = worker.submit(detect, cv, runner, frame)
    finally:
        camera.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", type=int, nargs="?", default=0, help="camera index (default 0)")
    args = parser.parse_args()
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise SystemExit("Open a terminal on the KV260 desktop to run the camera window")
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("Install python3-opencv on the KV260 desktop") from exc
    try:
        show(cv2, args.device,
             command(Path(__file__).resolve().parent, Path("/lib/firmware/xilinx/flint")))
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        raise SystemExit(f"FLINT_ERROR stage=camera {exc}") from exc
    except KeyboardInterrupt:
        pass
