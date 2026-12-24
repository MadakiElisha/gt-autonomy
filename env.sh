# Enter the project:  source env.sh
# Affects only the current terminal. Close it to return to normal.
#
# Terminals on the dev PC start with ROS 2 Jazzy sourced and the ArduPilot
# virtual environment active. Both are removed here so nothing leaks in.
_gt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Print a colon-separated path list without entries that start with a prefix
_gt_strip() {
  printf '%s' "$1" | tr ':' '\n' | awk -v p="$2" 'NF && index($0, p) != 1' | paste -sd: -
}

# Leave any active virtual environment. Its "deactivate" function may not exist
# in this shell if .profile activated it, so clean PATH as well.
_gt_old_venv="${VIRTUAL_ENV:-}"
if declare -F deactivate >/dev/null; then deactivate; fi
if [ -n "$_gt_old_venv" ]; then PATH="$(_gt_strip "$PATH" "$_gt_old_venv/")"; fi
unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT PYTHONHOME

# Remove the system ROS 2 and Gazebo
PATH="$(_gt_strip "$PATH" /opt/ros/)"
LD_LIBRARY_PATH="$(_gt_strip "${LD_LIBRARY_PATH:-}" /opt/ros/)"
export PATH LD_LIBRARY_PATH
[ -n "$LD_LIBRARY_PATH" ] || unset LD_LIBRARY_PATH
unset PYTHONPATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
unset ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION RMW_IMPLEMENTATION
unset GZ_SIM_RESOURCE_PATH GZ_SIM_SYSTEM_PLUGIN_PATH GZ_CONFIG_PATH

# Private channels, so our topics never mix with the drone projects
export ROS_DOMAIN_ID=42
export GZ_PARTITION=gt_autonomy

if [ ! -d "$_gt_root/.venv" ]; then
  /usr/bin/python3 -m venv "$_gt_root/.venv" || {
    rm -rf "$_gt_root/.venv"
    echo "Could not create the environment. Try: sudo apt install python3-venv"
    return 1
  }
fi
source "$_gt_root/.venv/bin/activate"
cd "$_gt_root" || return 1
unset _gt_root _gt_old_venv
unset -f _gt_strip
echo "gt-autonomy ready: $(python --version), ROS domain $ROS_DOMAIN_ID"
