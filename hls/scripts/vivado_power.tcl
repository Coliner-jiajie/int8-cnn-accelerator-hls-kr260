# Post-implementation power estimate of one HLS design (out-of-context, vectorless).
#
# Usage (space-free build tree, see run.ps1):
#   set STAGE=s4_flow & vivado -mode batch -source vivado_power.tcl
# Environment variables:
#   STAGE      stage folder name in the build tree, e.g. s4_flow (must have been through csynth)
#   BUILD_DIR  build tree root (default D:/eecs298_build)
#   CLOCK_NS   clock period for the constraint (default 5 = 200 MHz)
#
# Reads the Verilog written by Vitis HLS (<BUILD_DIR>/<STAGE>/hls/syn/verilog), synthesizes and implements it
# out of context on the KR260 part, and writes utilization, timing and power reports to
# <BUILD_DIR>/power/<STAGE>/. Power uses Vivado default switching activity (vectorless), so it is an estimate
# of the accelerator core only: no I/O, no processing system, no memory interface.

proc envor {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}

set STAGE    $::env(STAGE)
set BUILD    [string map {\\ /} [envor BUILD_DIR "D:/eecs298_build"]]
set CLOCK_NS [envor CLOCK_NS 5]
set PART     xck26-sfvc784-2LV-c
set SRC      "$BUILD/$STAGE/hls/syn/verilog"
set OUT      "$BUILD/power/$STAGE"
file mkdir $OUT

# HLS ROM modules read their .dat initialization files relative to the working directory.
cd $SRC
read_verilog [glob *.v]
synth_design -top cnn_top -part $PART -mode out_of_context
create_clock -period $CLOCK_NS -name ap_clk [get_ports ap_clk]
opt_design
place_design
route_design

report_utilization    -file "$OUT/utilization.rpt"
report_timing_summary -file "$OUT/timing.rpt"
report_power          -file "$OUT/power.rpt"
write_checkpoint -force "$OUT/routed.dcp"
puts "== done $STAGE"
