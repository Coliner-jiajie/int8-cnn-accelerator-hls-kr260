# One Tcl flow for every stage. Driven by environment variables set by hls/run.ps1:
#   HLS_ROOT   space-free path to the hls/ folder (sources, headers, data)
#   STAGE      stage folder name, e.g. s0_fp32
#   STEPS      any of: csim csynth cosim   (default "csim csynth")
#   CSIM_N     images for C simulation     (default 10000)
#   COSIM_N    images for co-simulation    (default 2)
#   CLOCK_NS   target clock period in ns   (default 5 = 200 MHz)
# The current directory is the build directory (outside OneDrive).

proc envor {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}

set ROOT     [string map {\\ /} $::env(HLS_ROOT)]
set STAGE    $::env(STAGE)
set STEPS    [envor STEPS "csim csynth"]
set CSIM_N   [envor CSIM_N 10000]
set COSIM_N  [envor COSIM_N 2]
set CLOCK_NS [envor CLOCK_NS 5]
set PART     xck26-sfvc784-2LV-c
set DATA     "$ROOT/data"
set INC      "-I$ROOT/include -I$ROOT/common -I$ROOT/$STAGE"

puts "== stage $STAGE | steps: $STEPS | clock $CLOCK_NS ns | part $PART"

# Unified-IDE component (2025.x), so the results can also be opened in the Vitis IDE.
# The component is always recreated (Tcl-created components do not remember their files),
# so co-simulation must run together with synthesis: -Steps "csynth cosim".
open_component -reset $STAGE -flow_target vivado
set_top cnn_top
foreach f [glob -directory "$ROOT/$STAGE" *.cpp] {
    add_files $f -cflags $INC
}
add_files -tb "$ROOT/common/tb.cpp" -cflags $INC
add_files -tb "$ROOT/common/golden.cpp" -cflags $INC
set_part $PART
create_clock -period $CLOCK_NS -name default

if {[lsearch $STEPS csim] >= 0} {
    # -O: optimized build, needed to get through 10000 images in reasonable time
    csim_design -O -argv "$CSIM_N $DATA"
}
if {[lsearch $STEPS csynth] >= 0} {
    csynth_design
}
if {[lsearch $STEPS cosim] >= 0} {
    cosim_design -argv "$COSIM_N $DATA"
}
exit
