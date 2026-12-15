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

READONLY_UNLOCKED=0
restore_readonly() {
  if [[ "$READONLY_UNLOCKED" -eq 1 ]]; then
    echo "Re-enabling steamos-readonly..."
    steamos-readonly enable || echo "WARNING: Failed to re-enable steamos-readonly; run 'sudo steamos-readonly enable' manually." >&2
    READONLY_UNLOCKED=0
  fi
}

require_steamos_tools() {
  for tool in steamos-readonly update-grub systemctl; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo "ERROR: Required SteamOS tool '$tool' not found. This script is intended for SteamOS." >&2
      exit 1
    fi
  done
}

case "$CMD" in
  apply)
    if [[ "$(id -u)" -ne 0 ]]; then
      echo "ERROR: apply must be run as root (use sudo)." >&2
      exit 1
    fi
    require_steamos_tools
    trap restore_readonly EXIT

    echo "[1/5] Disabling steamos-readonly..."
    steamos-readonly disable
    READONLY_UNLOCKED=1

    echo "[2/5] Writing GRUB drop-in (${GIB} GiB: pages=${PAGES}, gttsize=${MIB})..."
    mkdir -p /etc/default/grub.d
    cat > "$GRUB_DROPIN" << EOF
# Managed by setup_steamos_gtt_12gb.sh (idempotent; avoids duplicate kernel args)
GRUB_CMDLINE_LINUX="\$(echo "\${GRUB_CMDLINE_LINUX}" | sed -E 's/(^| )(ttm\.pages_limit|ttm\.page_pool_size|amdgpu\.gttsize)=[^ ]+//g')"
GRUB_CMDLINE_LINUX="\${GRUB_CMDLINE_LINUX} ttm.pages_limit=${PAGES} ttm.page_pool_size=${PAGES} amdgpu.gttsize=${MIB}"
EOF

    echo "[3/5] Registering atomic-update allowlist..."
    mkdir -p /etc/atomic-update.conf.d
    cat > "$KEEP_FILE" << EOF
${GRUB_DROPIN}
${SERVICE_FILE}
${KEEP_FILE}
EOF

    echo "[4/5] Installing self-healing systemd sync service..."
    cat > "$SERVICE_FILE" << EOF
[Unit]
Description=Synchronize GTT/TTM limits into GRUB if missing after SteamOS update
After=local-fs.target
DefaultDependencies=no

[Service]
Type=oneshot
ExecStart=/bin/bash -c 'if ! grep -q "ttm.pages_limit=${PAGES}" /proc/cmdline; then ro=0; if command -v steamos-readonly >/dev/null 2>&1 && steamos-readonly status 2>/dev/null | grep -qi enabled; then steamos-readonly disable && ro=1; fi; trap "[ \"\$ro\" -eq 1 ] && steamos-readonly enable || true" EXIT; /usr/bin/update-grub; fi'

[Install]
WantedBy=multi-user.target
EOF
    systemctl daemon-reload
    systemctl enable gtt-limit-grub-sync.service

    echo "[5/5] Running update-grub and re-enabling steamos-readonly..."
    update-grub
    restore_readonly

    echo "=== Verifying /efi/EFI/steamos/grub.cfg ==="
    if [[ -r /efi/EFI/steamos/grub.cfg ]]; then
      grep -oE 'ttm\.pages_limit=[0-9]+|ttm\.page_pool_size=[0-9]+|amdgpu\.gttsize=[0-9]+' /efi/EFI/steamos/grub.cfg | sort -u || echo "(parameters not found in /efi/EFI/steamos/grub.cfg)"
    else
      echo "(/efi/EFI/steamos/grub.cfg not readable; verify GRUB config manually)"
    fi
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
    require_steamos_tools
    trap restore_readonly EXIT

    steamos-readonly disable
    READONLY_UNLOCKED=1
    systemctl disable --now gtt-limit-grub-sync.service 2>/dev/null || true
    rm -f "$SERVICE_FILE" "$GRUB_DROPIN" "$KEEP_FILE"
    systemctl daemon-reload
    update-grub
    restore_readonly
    echo "Reverted to stock SteamOS GTT configuration. Reboot to take effect."
    ;;

  *)
    echo "Usage: $0 {apply [12|10]|verify|revert}" >&2
    exit 1
    ;;
esac
