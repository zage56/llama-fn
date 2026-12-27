#!/usr/bin/env bash
# D-P1-07 (Almond CPU/NVMe Wake Tuning): keep CPU cores on performance governor,
# prevent deep C-state sleep via /dev/cpu_dma_latency=0 while PID runs, and disable NVMe APST auto-sleep.
set -euo pipefail

MODE="${1:-enable}"
if [[ "$MODE" == "enable" ]]; then
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
        [[ -w "$g" ]] && echo performance > "$g" 2>/dev/null || sudo -n tee "$g" <<< performance >/dev/null 2>&1 || true
    done
    for nv in /sys/class/nvme/nvme*/power/control; do
        [[ -w "$nv" ]] && echo on > "$nv" 2>/dev/null || sudo -n tee "$nv" <<< on >/dev/null 2>&1 || true
    done
    if [[ -w /proc/sys/kernel/numa_balancing ]]; then
        echo 0 > /proc/sys/kernel/numa_balancing 2>/dev/null || true
    elif [[ -e /proc/sys/kernel/numa_balancing ]]; then
        sudo -n tee /proc/sys/kernel/numa_balancing <<< 0 >/dev/null 2>&1 || true
    fi
    echo "almond_wake: gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a) nvme=$(cat /sys/class/nvme/nvme0/power/control 2>/dev/null || echo n/a) numa_bal=$(cat /proc/sys/kernel/numa_balancing 2>/dev/null || echo n/a)"
elif [[ "$MODE" == "hold-dma" ]]; then
    # Hold /dev/cpu_dma_latency=0 while parent/target PID is alive
    TARGET_PID="${2:-}"
    exec sudo -n python3 -c "
import os, struct, time, sys
pid = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else 0
fd = os.open('/dev/cpu_dma_latency', os.O_WRONLY)
os.write(fd, struct.pack('<i', 0))
try:
    while True:
        if pid > 0:
            try:
                os.kill(pid, 0)
            except OSError:
                break
        time.sleep(1.0)
finally:
    os.close(fd)
" "$TARGET_PID"
fi
