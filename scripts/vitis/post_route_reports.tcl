if {$argc != 2} {
  puts stderr "FLINT_ERROR stage=route usage: post_route_reports.tcl <routed.dcp|prj.xpr> <report-directory>"
  exit 2
}

set design [file normalize [lindex $argv 0]]
set report_dir [file normalize [lindex $argv 1]]

if {![file exists $design]} {
  puts stderr "FLINT_ERROR stage=route Missing design $design"
  exit 2
}

file mkdir $report_dir
if {[file extension $design] eq ".xpr"} {
  open_project -read_only $design
  open_run impl_1
} else {
  open_checkpoint $design
}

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

foreach {check delay} {setup max hold min} {
  set path [get_timing_paths -delay_type $delay -max_paths 1]
  if {![llength $path]} { error "FLINT_ERROR stage=route No routed $check path" }
  set slack [get_property SLACK $path]
  puts "FLINT_TIMING check=$check worst_slack_ns=$slack"
  if {$slack < 0} { error "FLINT_ERROR stage=route Routed $check violation" }
}
close_design
