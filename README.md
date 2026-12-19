# w&r —  Wear & Tear

A lightweight Linux application for monitoring hardware wear, health, and thermal stress.

Built with Rust and raylib.

## Screenshots
### Overview
![w1](assets/w1.png)

### Storage
![w2](assets/w2.png)

### Battery
![w3](assets/w3.png)

### Thermals
![w4](assets/w4.png)

### Alerts
![w5](assets/w5.png)

## Installation

### Requirements

- Linux
- Rust and Cargo
- A C compiler and the system development libraries required by raylib
- `smartmontools` for NVMe SMART diagnostics
- NVIDIA drivers for NVIDIA-specific GPU metrics (optional)

On Arch Linux:

```bash
sudo pacman -S --needed base-devel rust cmake smartmontools \
    libx11 libxrandr libxi libxcursor libxinerama mesa
```

### Build from source

```bash
git clone https://github.com/vamsi200/wr.git
cd wr
cargo build --release
```

Run directly:

```bash
cargo run --release
```

Or install using Cargo:

```bash
cargo install --path .
```

## Storage permissions

NVMe SMART diagnostics require elevated device access on most Linux systems.

w&r invokes `smartctl` through non-interactive `sudo`.

Verify that SMART data is accessible:

```bash
sudo smartctl -a -j /dev/nvme0
```

To allow unattended SMART collection, use `sudo visudo` to configure a narrowly scoped permission for your specific device:

```sudoers
YOUR_USERNAME ALL=(root) NOPASSWD: /usr/bin/smartctl -a -j /dev/nvme0
```

Replace `YOUR_USERNAME` and the device path as appropriate.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| `1` | Overview |
| `2` | Storage |
| `3` | Battery |
| `4` | Thermals |
| `5` | Alerts |
| `Tab` / `Shift+Tab` | Navigate overview cards |
| `Enter` | Open selected section or return |
| `F1` / `F2` / `F3` | Toggle CPU, GPU, and SSD graph traces |
| `J` / `K` | Scroll down / up |
| `R` | Refresh hardware readings |
| `P` / `Space` | Pause or resume monitoring |
| `T` | Cycle polling interval |
| `H` | Cycle history range |
| `E` | Export JSON report |
| `C` | Copy JSON report |
| `U` / `B` / `S` | Increase CPU, battery, or SSD warning threshold |
| `Shift+U/B/S` | Decrease corresponding threshold |
| `D` | Cycle color theme |
| `/` | Show keyboard shortcuts |
| `Esc` | Dismiss overlays |
| `Q` | Quit |

## Data sources

w&r collects hardware information directly from Linux system interfaces and device-specific diagnostic tools.

| Component | Source |
| --- | --- |
| NVMe storage | `smartctl`, `/sys/class/nvme` |
| Battery | `/sys/class/power_supply` |
| Temperature sensors | `/sys/class/hwmon` |
| Fan speeds | `/sys/class/hwmon` |
| CPU thermal throttling | `/sys/devices/system/cpu` |
| NVIDIA GPU | NVML, with `nvidia-smi` as a fallback |

NVML is loaded dynamically at runtime. Building w&r does not require the NVIDIA SDK or a link-time dependency on NVIDIA's proprietary libraries.

Hardware sampling runs on a separate thread from the graphical interface.

## Local data

Preferences live in `~/.config/wr/config.toml`. Edits take effect while the app runs. On first launch, missing preferences are imported from the old `settings.json` if available. The app leaves that file untouched.

```toml
[ui]
theme = "Dark"
zoom_pct = 100

[monitor]
refresh_seconds = 30

[alerts]
cpu_celsius = 85
battery_health_percent = 80
ssd_wear_percent = 80
```

History and exported reports remain under

```text
$XDG_STATE_HOME/w-and-r/
```

If `XDG_STATE_HOME` is not set, the default location is:

```text
~/.local/state/w-and-r/
├── history.json
└── report.json
```

Historical data is collected while the application is running.
