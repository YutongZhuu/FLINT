#!/usr/bin/env bash
# Called in the fresh upload directory under the remote job lock. Leave the
# current job intact until its kernel and synthesis reports are staged.
set -euo pipefail
previous=$1
reports=$previous/result/reports

reject() {
  echo "FLINT_ERROR stage=hls-relink $1 Run make hls-build with the desired settings." >&2
  exit 2
}

[[ -f $previous/pid && -s $previous/build/flint_npu.xo && -f $reports/link.log ]] ||
  reject "No compiled kernel from a previous link."
[[ -s $reports/compile.log && -d $reports/flint_npu &&
   ( -s $reports/flint_npu_csynth.rpt || -s $reports/csynth.rpt ) ]] ||
  reject "Incomplete synthesis reports."
cmp -s vitis.env "$previous/vitis.env" || reject "Build settings changed."
diff -qr hw/hls "$previous/hw/hls" >/dev/null || reject "Kernel sources changed."

mkdir -p build result/reports
cp "$previous/build/flint_npu.xo" build/
if [[ -f $previous/build/compile.sha256 ]]; then
  # Check the staged files against the inputs and object from compilation.
  sha256sum -c "$previous/build/compile.sha256" >/dev/null ||
    reject "Compiled kernel or build inputs changed."
else
  # The first retry can use the failed 3acc3c8 job, which predates manifests.
  # Only accept its known compiler script with the same settings and sources.
  builder=dc854a5ca9c5dd0fe22e15a1a751812896a0f85ea7b02e0f61eec6a8356e8253
  echo "$builder  $previous/scripts/vitis/build.sh" | sha256sum -c - >/dev/null ||
    reject "Unknown build without a compile manifest."
fi

# Never carry over a link directory, completion marker, firmware or timing data.
shopt -s nullglob
cp -R "$reports/compile.log" "$reports/flint_npu" "$reports/"*csynth.{rpt,xml} result/reports/
