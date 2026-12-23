# Resolve paths before Vitis changes directories to generate simulation files.
set root [file normalize [file join [file dirname [info script]] .. ..]]
set design [file join $root hw hls Npu.cpp]
set bench [file join $root tests npu cosim.cpp]
foreach source [list $design $bench] {
    if {![file isfile $source]} {error "Missing simulation input $source"}
}

set width 16
if {[info exists ::env(MAC_CHANNELS)]} {set width $::env(MAC_CHANNELS)}
if {$width ni {8 16 32}} {error "MAC_CHANNELS must be 8, 16 or 32"}
set test full
if {[info exists ::env(COSIM_CASE)]} {set test $::env(COSIM_CASE)}
if {$test ni {full diagnose copy minimal partial results codes local stem-ddr stem-sram compact original}} {
    error "Unknown COSIM_CASE $test"
}
set trace port
if {[info exists ::env(COSIM_TRACE)]} {set trace $::env(COSIM_TRACE)}
if {$trace ni {none port all}} {error "COSIM_TRACE must be none, port or all"}

# Keep prior logs and partial waveforms, including runs killed by a timeout.
set project [file join $root build cosim-$width-$test-[clock seconds]-[pid]]
if {[file exists $project]} {error "Project already exists at $project"}
file mkdir [file dirname $project]
puts "FLINT_COSIM channels=$width case=$test trace=$trace project=$project"
set flags "-std=c++14 -I\"[file dirname $design]\" -DFLINT_VITIS_COSIM -DFLINT_MAC_CHANNELS=$width"
open_project $project
set_top flint_npu
add_files $design -cflags $flags
add_files -tb $bench -cflags $flags
open_solution solution -flow_target vitis
set_part xck26-sfvc784-2LV-c
create_clock -period 5
csim_design -argv $test
csynth_design
# The Dataflow Viewer needs at least two top-level transactions.
set options [list -rtl verilog -trace_level $trace -argv $test]
if {$test in {full diagnose}} {lappend options -enable_dataflow_profiling}
cosim_design {*}$options
exit
