if {$argc != 3} {
  puts stderr "usage: post_route_reports.tcl <routed.dcp> <report-directory> <target-hz>"
  exit 2
}

set routed_checkpoint [file normalize [lindex $argv 0]]
set report_dir [file normalize [lindex $argv 1]]

if {![file exists $routed_checkpoint]} {
  puts stderr "error: routed checkpoint does not exist: $routed_checkpoint"
  exit 2
}

file mkdir $report_dir
open_checkpoint $routed_checkpoint

report_timing_summary \
  -file [file join $report_dir timing_summary.rpt]
report_clocks -file [file join $report_dir clocks.rpt]
report_utilization \
  -file [file join $report_dir utilization.rpt]
report_utilization \
  -hierarchical \
  -hierarchical_depth 6 \
  -file [file join $report_dir utilization_hierarchical.rpt]
report_power \
  -file [file join $report_dir power.rpt]

# Reject routed timing violations before the firmware bundle is marked complete.
foreach {check delay} {setup max hold min} {
  set paths [get_timing_paths -delay_type $delay -max_paths 1]
  if {![llength $paths]} {
    puts stderr "No routed $check timing path"
    exit 1
  }
  set slack [get_property SLACK [lindex $paths 0]]
  puts "Worst routed $check slack $slack ns"
  if {![string is double -strict $slack] || $slack < 0} {
    puts stderr "Invalid or negative $check slack"
    exit 1
  }
}

# Platform clock selection can round the requested frequency. Some routed
# checkpoints flatten the ap_clk pins, so keep the full clock report as well.
set target [lindex $argv 2]
foreach kernel {conv1x1_i8_kernel conv3x3_i8_kernel} {
  set pins [get_pins -quiet -hierarchical -filter "NAME =~ *${kernel}*/ap_clk"]
  set clocks {}
  if {[llength $pins]} {
    set clocks [get_clocks -quiet -of_objects $pins]
  }
  if {![llength $clocks]} {
    puts "WARNING: Check $kernel clock against $target Hz in clocks.rpt"
  }
  foreach clk $clocks {
    set hz [expr {round(1.0e9 / [get_property PERIOD $clk])}]
    puts "$kernel clock $clk constrained to $hz Hz (target $target Hz)"
    if {abs($hz - $target) > 0.001 * $target} {
      puts "WARNING: $kernel clock differs from the requested frequency"
    }
  }
}
close_design
