# Run in the repository root with the Vitis 2022.1 environment loaded.
set width 16
if {[info exists ::env(MAC_CHANNELS)]} {
    set width $::env(MAC_CHANNELS)
}
if {$width ni {8 16 32}} {
    error "MAC_CHANNELS must be 8, 16 or 32"
}
set flags "-std=c++14 -I[file normalize hw/hls] -DFLINT_VITIS_COSIM -DFLINT_MAC_CHANNELS=$width"
file mkdir build
open_project -reset build/cosim-$width
set_top flint_npu
add_files hw/hls/Npu.cpp -cflags $flags
add_files -tb tests/npu/cosim.cpp -cflags $flags
open_solution -reset solution -flow_target vitis
set_part xck26-sfvc784-2LV-c
create_clock -period 5
csim_design
csynth_design
cosim_design -rtl verilog -enable_dataflow_profiling -trace_level all
exit
