#!/usr/bin/env bash
set -euo pipefail

CMD="${1:-verify}"
GIB="${2:-12}"

case "$GIB" in
  12) PAGES=3145728; MIB=12288 ;;
  10) PAGES=2621440; MIB=10240 ;;
  *)
    echo "Usage: $0 {apply [12|10]|verify|revert}" >&2
    exit 1
    ;;
esac

GRUB_DROPIN="/etc/default/grub.d/99-gtt-limit.cfg"
KEEP_FILE="/etc/atomic-update.conf.d/99-gtt-limit.conf"
SERVICE_FILE="/etc/systemd/system/gtt-limit-grub-sync.service"

case "$CMD" in
  apply)
    if [[ "$(id -u)" -ne 0 ]]; then
      echo "ERROR: apply must be run as root (use sudo)." >&2
      exit 1
    fi

    echo "[1/5] Disabling steamos-readonly..."
    steamos-readonly disable

    echo "[2/5] Writing GRUB drop-in (${GIB} GiB: pages=${PAGES}, gttsize=${MIB})..."
    mkdir -p /etc/default/grub.d
    cat > "$GRUB_DROPIN" << EOF
GRUB_CMDLINE_LINUX="\${GRUB_CMDLINE_LINUX} ttm.pages_limit=${PAGES} ttm.page_pool_size=${PAGES} amdgpu.gttsize=${MIB}"
EOF

    echo "[3/5] Registering atomic-update allowlist..."
    mkdir -p /etc/atomic-update.conf.d
    cat > "$KEEP_FILE" << EOF
${GRUB_DROPIN}
EOF

    echo "[4/5] Installing self-healing systemd sync service..."
    cat > "$SERVICE_FILE" << EOF
[Unit]
Description=Synchronize GTT/TTM limits into GRUB if missing after SteamOS update
After=local-fs.target
DefaultDependencies=no

[Service]
Type=oneshot
ExecStart=/bin/bash -c 'grep -q "ttm.pages_limit=${PAGES}" /proc/cmdline || /usr/bin/update-grub'

[Install]
WantedBy=multi-user.target
EOF
    systemctl daemon-reload
    systemctl enable gtt-limit-grub-sync.service

    echo "[5/5] Running update-grub and re-enabling steamos-readonly..."
    update-grub
    steamos-readonly enable

    echo "=== Verifying /efi/EFI/steamos/grub.cfg ==="
    grep -oE 'ttm\.pages_limit=[0-9]+|ttm\.page_pool_size=[0-9]+|amdgpu\.gttsize=[0-9]+' /efi/EFI/steamos/grub.cfg | sort -u
    echo "DONE. Reboot to activate ${GIB} GiB GTT."
    ;;

  verify)
    echo "=== /proc/cmdline ==="
    grep -oE 'ttm\.pages_limit=[0-9]+|ttm\.page_pool_size=[0-9]+|amdgpu\.gttsize=[0-9]+' /proc/cmdline || echo "(not yet active in /proc/cmdline)"
    echo "=== mem_info_gtt_total ==="
    for f in /sys/class/drm/card*/device/mem_info_gtt_total; do
      [ -r "$f" ] && echo "$f: $(cat "$f") bytes"
    done
    echo "=== systemd service ==="
    systemctl is-enabled gtt-limit-grub-sync.service 2>&1 || true
    ;;

  revert)
    if [[ "$(id -u)" -ne 0 ]]; then
      echo "ERROR: revert must be run as root (use sudo)." >&2
      exit 1
    fi
    steamos-readonly disable
    systemctl disable --now gtt-limit-grub-sync.service 2>/dev/null || true
    rm -f "$SERVICE_FILE" "$GRUB_DROPIN" "$KEEP_FILE"
    systemctl daemon-reload
    update-grub
    steamos-readonly enable
    echo "Reverted to stock SteamOS GTT configuration. Reboot to take effect."
    ;;

  *)
    echo "Usage: $0 {apply [12|10]|verify|revert}" >&2
    exit 1
    ;;
esac
