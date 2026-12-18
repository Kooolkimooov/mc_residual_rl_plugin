#!/usr/bin/env bash
# Runs the G1 deployment: MCControlG1 (mc_unitree2) with the base controller and ResidualPolicy,
# against unitree_mujoco or the real robot, from the configurations the build generates in
# build/tests/ (see G1.md's "MCControlG1 run" section).
#
#   scripts/run_g1.sh sim   [--filter F] [--base-only] [--robot MODULE] [--no-cart]
#   scripts/run_g1.sh robot <interface> [--filter F] [--base-only] [--robot MODULE]
#   scripts/run_g1.sh arm | disarm
#
# sim    Starts MCControlG1, then unitree_mujoco with the cart scene, on the loopback interface.
# robot  Writes the robot's configuration (the generated one with <interface> instead of the
#        loopback) and starts MCControlG1 with its sensor dashboard.
# arm, disarm
#        Press Plugins > ResidualPolicy > Arm or Disarm in the running controller.
#
# The script presses no key: Enter goes to MCControlG1 in this terminal, Backspace (sim) to the
# simulator window. The plugin starts in shadow. Ctrl-C stops what the script started, and the
# script then prints the log's path.
#
# --filter     closest_safe or mc_rtc_qp (default mc_rtc_qp): the configuration
#              build/tests/unitree_<F>.yaml.
# --base-only  Leaves ResidualPolicy out: the base controller runs alone.
# --robot      MainRobot instead of the export's module. LMC/G1_37.4kg, from LocomanipController,
#              is that G1 with its links scaled to the real robot's 37.4 kg (the URDF and
#              unitree_mujoco's model weigh 33.3 kg). It keeps the module name g1_29dof_rev_1_0,
#              which the plugin checks.
# --no-cart    (sim) Scene without the cart, build/tests/unitree/scene_g1.xml, as on the real
#              robot's first tests: the cart then exists only in the controller.
#
# Environment: RESIDUAL_POLICY_BUILD (default <repo>/build), UNITREE_MUJOCO (default the build's
# RESIDUAL_POLICY_UNITREE_MUJOCO). MCControlG1 must be on PATH.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
build=${RESIDUAL_POLICY_BUILD:-$repo/build}

die() { printf 'run_g1: %s\n' "$*" >&2; exit 1; }
say() { printf '\033[1m[run_g1]\033[0m %s\n' "$*"; }
usage() { sed -n '6,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,3\}//' >&2; exit 2; }

press() {
  [[ -x $build/gui_button ]] || die "no $build/gui_button: build the project with BUILD_TESTING"
  "$build/gui_button" Plugins/ResidualPolicy "$1"
}

# Copies build/tests/unitree_<filter>.yaml to $1, without the plugin when --base-only, with the
# --robot MainRobot, and with network interface $2 when given.
write_config() {
  local out=$1 iface=${2:-} src=$build/tests/unitree_$filter.yaml
  [[ -f $src ]] || die "no $src: configure the build with a G1 export (and BUILD_TESTING)"
  if ((base_only)); then
    grep -v -E '^(Plugins|GlobalPluginPaths|ControllerModulePaths):' "$src" >"$out"
  else
    cp "$src" "$out"
  fi
  if [[ -n $robot ]]; then
    [[ $(grep -c '^MainRobot:' "$out") == 1 ]] || die "$src has no single MainRobot line"
    sed -i "s|^MainRobot:.*|MainRobot: \"$robot\"|" "$out"
  fi
  if [[ -n $iface ]]; then
    [[ $(grep -c '^ *network-interface: lo$' "$out") == 1 ]] || die "$src has no single 'network-interface: lo' line"
    sed -i "s/^\( *network-interface:\) lo$/\1 $iface/" "$out"
  fi
}

# The run's MainRobot and whether the plugin runs, from the written $config.
run_summary() {
  local main_robot
  main_robot=$(sed -n 's/^MainRobot: *"\{0,1\}\([^"]*\)"\{0,1\}.*/\1/p' "$config" | head -1)
  printf 'MainRobot %s, %s' "$main_robot" \
    "$( ((base_only)) && echo 'base controller only (no ResidualPolicy)' || echo "ResidualPolicy with the $filter filter")"
}

arm_hint() {
  if ((base_only)); then
    echo "  The base controller runs alone (--base-only)."
  else
    echo "  The plugin starts in shadow. Arm from another terminal before the walk starts:"
    echo "    $repo/scripts/run_g1.sh arm"
  fi
}

refuse_if_running() {
  local p
  for p in "$@"; do
    if pgrep -x "$p" >/dev/null; then
      die "$p is already running (pid $(pgrep -x "$p" | tr '\n' ' ')): stop it first"
    fi
  done
}

# Stops process $1 with SIGTERM, then SIGKILL. Not SIGINT: MCControlG1 has kept running after
# one.
stop_process() {
  local pid=$1 sig i
  for sig in TERM KILL; do
    kill -0 "$pid" 2>/dev/null || return 0
    kill -"$sig" "$pid" 2>/dev/null || return 0
    for i in 1 2 3 4 5 6; do
      kill -0 "$pid" 2>/dev/null || return 0
      sleep 0.5
    done
  done
}

mc_pid= sim_pid= stamp=
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  [[ -n $mc_pid ]] && stop_process "$mc_pid"
  [[ -n $sim_pid ]] && stop_process "$sim_pid"
  if [[ -n $stamp ]]; then
    # The newest log of the configuration's controller written during the run.
    local name log
    name=$(sed -n 's/^Enabled: *\([A-Za-z0-9_]*\).*/\1/p' "$config" | head -1)
    log=$(find "${TMPDIR:-/tmp}" -maxdepth 1 -name "mc-control-$name-*.bin" ! -name '*-latest.bin' \
      -newer "$stamp" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
    rm -f "$stamp"
    [[ -n $log ]] && say "log: $log"
  fi
  exit "$status"
}

# Starts MCControlG1 on $config, reading Enter from this terminal. MCControlG1 reads its Unitree
# section only from MC_RTC_CONTROLLER_CONFIG, so the file goes there too.
start_mccontrolg1() {
  stamp=$(mktemp "${TMPDIR:-/tmp}/run_g1.XXXXXX")
  trap cleanup EXIT
  trap 'exit 130' INT TERM
  MC_RTC_CONTROLLER_CONFIG=$config MCControlG1 --conf "$config" "$@" </dev/tty &
  mc_pid=$!
}

run_sim() {
  refuse_if_running MCControlG1 unitree_mujoco mc_mujoco
  local unitree_mujoco=${UNITREE_MUJOCO:-$(sed -n 's/^RESIDUAL_POLICY_UNITREE_MUJOCO:PATH=//p' "$build/CMakeCache.txt" 2>/dev/null)}
  [[ -n $unitree_mujoco ]] || die "no unitree_mujoco checkout: set UNITREE_MUJOCO or configure with -DRESIDUAL_POLICY_UNITREE_MUJOCO"
  local sim_bin=$unitree_mujoco/simulate/build/unitree_mujoco scene=$build/tests/unitree/scene_g1_cart.xml
  local respawn="the robot and the cart respawn"
  if ((no_cart)); then
    scene=$build/tests/unitree/scene_g1.xml
    respawn="the robot respawns"
  fi
  [[ -x $sim_bin ]] || die "no $sim_bin: build unitree_mujoco's simulator"
  [[ -f $scene ]] || die "no $scene: configure the build with -DRESIDUAL_POLICY_UNITREE_MUJOCO"

  config=$(mktemp -d "${TMPDIR:-/tmp}/run_g1.XXXXXX")/unitree_$filter.yaml
  write_config "$config"
  local sim_out=${config%/*}/unitree_mujoco.out
  say "sim run: $config"
  printf '%s\n' \
    "  $(run_summary)$( ((no_cart)) && echo ', no cart in the simulator')" \
    "" \
    "  1. At \"Waiting in the air\", press Backspace in the MuJoCo window: the G1 falls before" \
    "     the first command, and $respawn in the stance." \
    "  2. Enter here: \"Waiting on the ground\". Enter again: \"Running Controller\"." \
    "$(arm_hint)" \
    "  Ctrl-C stops MCControlG1 and unitree_mujoco. Simulator output: $sim_out" \
    ""
  start_mccontrolg1
  (cd "$unitree_mujoco/simulate" && exec "$sim_bin" -r g1 -s "$scene" -i 1 -n lo) >"$sim_out" 2>&1 &
  sim_pid=$!
  while kill -0 "$mc_pid" 2>/dev/null && kill -0 "$sim_pid" 2>/dev/null; do sleep 0.5; done
  kill -0 "$mc_pid" 2>/dev/null || say "MCControlG1 exited"
  kill -0 "$sim_pid" 2>/dev/null || say "unitree_mujoco exited"
}

run_robot() {
  local iface=$1
  refuse_if_running MCControlG1 mc_mujoco
  [[ $iface != lo ]] || die "lo is unitree_mujoco's interface: use 'sim'"
  ip link show dev "$iface" >/dev/null 2>&1 || die "no network interface $iface (ip -br addr lists them)"
  ip -4 -o addr show dev "$iface" | grep -q ' 192\.168\.123\.' ||
    die "$iface has no 192.168.123.x address: it is not on the robot's network"

  local dir=${XDG_STATE_HOME:-$HOME/.local/state}/mc_residual_rl_plugin
  mkdir -p "$dir"
  # Not config=...$( ((base_only)) && echo _base): without --base-only that substitution fails,
  # the assignment takes its status, and set -e ends the script without a word.
  config=$dir/g1_robot_$filter
  if ((base_only)); then config+=_base; fi
  if [[ -n $robot ]]; then config+=_${robot//[\/.]/_}; fi
  config+=.yaml
  write_config "$config" "$iface"
  say "robot run: $config"
  printf '%s\n' \
    "  network-interface: $iface, $(run_summary)" \
    "" \
    "  1. The robot hangs, reports mode_machine 5, and the emergency stop is in hand." \
    "  2. Enter: \"Waiting in the air\", still hanging." \
    "  3. Lower it onto its feet. Enter: \"Waiting on the ground\"." \
    "  4. Enter: \"Running Controller\"." \
    "$(arm_hint)" \
    "  Ctrl-C stops MCControlG1." \
    ""
  start_mccontrolg1 -s
  while kill -0 "$mc_pid" 2>/dev/null; do sleep 0.5; done
}

[[ $# -ge 1 ]] || usage
mode=$1
shift
iface=
if [[ $mode == robot ]]; then
  [[ $# -ge 1 && $1 != -* ]] || die "robot needs the robot's network interface (ip -br addr lists them)"
  iface=$1
  shift
fi
filter=mc_rtc_qp base_only=0 robot= no_cart=0 config=
while [[ $# -gt 0 ]]; do
  case $1 in
    --filter) filter=${2:?--filter needs closest_safe or mc_rtc_qp}; shift 2 ;;
    --base-only) base_only=1; shift ;;
    --robot) robot=${2:?--robot needs a robot module, e.g. LMC/G1_37.4kg}; shift 2 ;;
    --no-cart) no_cart=1; shift ;;
    -h|--help) usage ;;
    *) die "unknown option $1" ;;
  esac
done
[[ $filter == closest_safe || $filter == mc_rtc_qp ]] || die "--filter is closest_safe or mc_rtc_qp, not $filter"
[[ -z $robot || $robot =~ ^[A-Za-z0-9_./-]+$ ]] || die "--robot $robot is not a robot module name"
[[ $mode == sim ]] || ((!no_cart)) || die "--no-cart is for sim: the real robot's cart is whatever is in front of it"

case $mode in
  sim|robot) command -v MCControlG1 >/dev/null || die "MCControlG1 is not on PATH: source your mc_rtc environment" ;;
esac
case $mode in
  sim) run_sim ;;
  robot) run_robot "$iface" ;;
  arm) press Arm ;;
  disarm) press Disarm ;;
  *) usage ;;
esac
