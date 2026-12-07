# Security Policy

## Scope

`exl3deck` includes:
- A C11 host runtime (`src/inkling2_cli.c`, `src/amdgpu_pm4.c`, `src/safetensors_loader.c`, `src/bpe_tokenizer.c`) that parses local model checkpoints and submits PM4 compute command buffers directly to `/dev/dri/renderD*` via `libdrm_amdgpu`.
- Hand-written RDNA 2 (`gfx1033`) GPU assembly kernels (`src/*.s`).
- An optional privileged SteamOS helper script (`setup_steamos_gtt_12gb.sh`) that modifies GRUB kernel parameters (`ttm.pages_limit`, `ttm.page_pool_size`, `amdgpu.gttsize`) and installs a systemd unit to allow 12 GiB GTT allocations on Steam Deck OLED.

### Security Considerations

- **Untrusted checkpoints:** The safetensors and tokenizer parsers are designed for trusted local checkpoints (such as `grant-ai/Inkling-2-Mini-EXL3`). Avoid loading untrusted `.safetensors` or `tokenizer.json` files without reviewing bounds checks.
- **Direct PM4 submission:** Submitting malformed GPU command buffers or invalid GPU virtual addresses can trigger a GPU hang/reset (`amdgpu` ring timeout). Run `make verify-kernels` before executing modified assembly kernels.
- **Privileged GTT script:** `setup_steamos_gtt_12gb.sh apply` requires `sudo` and temporarily disables `steamos-readonly` to update GRUB. Review the script before running it, and use `sudo ./setup_steamos_gtt_12gb.sh revert` to restore stock SteamOS defaults.

## Reporting a Vulnerability

If you discover a security vulnerability (such as memory corruption in the checkpoint/tokenizer loaders, privilege escalation in the setup scripts, or unsafe kernel-driver interaction), please **do not** open a public issue.

Instead, report it privately via GitHub Security Advisories (if enabled on the repository) or by contacting the repository maintainers directly. Please include:
- A description of the vulnerability and its potential impact.
- Steps to reproduce or a minimal proof of concept.
- Affected files, commits, or hardware/OS versions.

We will acknowledge receipt and work with you on a coordinated fix.
