#!/usr/bin/env bash
# READ-ONLY check of this PC. Installs, changes and deletes nothing.
# Usage: bash check_pc.sh
have() { command -v "$1" >/dev/null 2>&1; }
title() { printf '\n== %s ==\n' "$1"; }
hide_login() { sed -E 's#://[^/@ ]+@#://***@#g'; }

title "Machine"
. /etc/os-release && echo "$PRETTY_NAME, kernel $(uname -r)"
lscpu | grep -E '^(Model name|CPU\(s\)):'
free -h | awk '/^Mem:/ {print "RAM: " $2 " total, " $7 " available"}'
df -h "$HOME" | awk 'NR==2 {print "Disk: " $4 " free of " $2}'
if have nvidia-smi; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else echo "nvidia-smi not found"; fi

title "Tools"
for t in git gh python3 cmake gcc docker; do
  if have "$t"; then echo "$t: $("$t" --version 2>/dev/null | head -n1)"
  else echo "$t: not installed"; fi
done
if have docker; then
  timeout 10 docker info >/dev/null 2>&1 && echo "docker: usable without sudo" \
    || echo "docker: not running, or needs sudo"
fi

title "Robotics packages"
echo "ROS: $(ls /opt/ros 2>/dev/null | xargs)"
dpkg-query -W -f='${Package} ${Version}\n' 'gz-harmonic' 'gz-jetty' 'gz-garden' \
  'ros-jazzy-desktop' 'ros-jazzy-ros-gz' 'nvidia-container-toolkit' 2>/dev/null \
  | awk 'NF==2'
for d in "$HOME"/PX4-Autopilot*; do
  [ -d "$d" ] && echo "$(basename "$d"): $(git -C "$d" describe --tags --always 2>/dev/null)"
done

title "Settings active in this terminal"
for v in ROS_DISTRO ROS_DOMAIN_ID RMW_IMPLEMENTATION GZ_PARTITION GZ_VERSION \
  GZ_SIM_RESOURCE_PATH GZ_SIM_SYSTEM_PLUGIN_PATH PYTHONPATH LD_LIBRARY_PATH \
  VIRTUAL_ENV ACADOS_SOURCE_DIR; do
  echo "$v=${!v:-}"
done

title "Startup lines that affect every project (.bashrc, .profile)"
grep -nE '^[^#]*(/opt/ros|setup\.(ba)?sh|ROS_|RMW_|GZ_|PYTHONPATH|LD_LIBRARY_PATH|activate|ardupilot|PX4)' \
  "$HOME/.bashrc" "$HOME/.profile" 2>/dev/null | hide_login | grep . || echo "none"

title "Git repository in the home folder"
if [ -d "$HOME/.git" ]; then
  echo "commits: $(git -C "$HOME" rev-list --count HEAD 2>/dev/null || echo 0)"
  echo "tracked files: $(git -C "$HOME" ls-files 2>/dev/null | wc -l)"
  echo "remotes:"; git -C "$HOME" remote -v 2>/dev/null | hide_login
else echo "none"; fi

title "Project folder"
[ -e "$HOME/gt-autonomy" ] && echo "~/gt-autonomy already exists" || echo "~/gt-autonomy is free to use"
