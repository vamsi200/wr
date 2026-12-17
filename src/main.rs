use raylib::prelude::*;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::mpsc,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn read(p: impl AsRef<Path>) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_owned())
}

fn num(p: impl AsRef<Path>) -> Option<f64> {
    read(p)?.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn dirs(p: impl AsRef<Path>) -> Vec<PathBuf> {
    let mut v: Vec<_> = fs::read_dir(p)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .collect();
    v.sort();
    v
}

fn name(p: &Path) -> String {
    p.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

fn data_dir() -> PathBuf {
    std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("w-and-r")
}

fn save(p: &Path, v: &Value) -> std::io::Result<()> {
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent)?;
    }

    let tmp = p.with_extension("tmp");
    fs::write(&tmp, serde_json::to_vec(v).map_err(std::io::Error::other)?)?;
    fs::rename(tmp, p)
}

fn load(p: &Path) -> Value {
    read(p)
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(Value::Null)
}

fn parse_gpus(csv: &str) -> Vec<Value> {
    csv.lines()
        .filter_map(|line| {
            let fields: Vec<_> = line.split(',').map(str::trim).collect();

            let [name, temp, load, used, total, power, limit] = fields.as_slice() else {
                return None;
            };

            let number = |s: &str| s.parse::<f64>().ok().filter(|n| n.is_finite());

            Some(json!({
                "source": "nvidia-smi",
                "name": name,
                "temp": number(temp),
                "load": number(load),
                "used": number(used),
                "total": number(total),
                "power": number(power),
                "limit": number(limit)
            }))
        })
        .collect()
}

fn nvidia() -> Vec<Value> {
    let result = Command::new("timeout")
        .args([
            "4s",
            "nvidia-smi",
            "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ])
        .output();

    match result {
        Ok(out) if out.status.success() => parse_gpus(&String::from_utf8_lossy(&out.stdout)),
        _ => Vec::new(),
    }
}

// Load NVIDIA's management library on the sampling thread only.
mod nvml {
    use super::*;
    use std::ffi::{CStr, c_char, c_void};

    type Device = *mut c_void;
    type Status = i32;
    type Power = unsafe extern "C" fn(Device, *mut u32) -> Status;

    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        total: u64,
        free: u64,
        used: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Usage {
        gpu: u32,
        memory: u32,
    }

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }

    pub struct Session {
        lib: *mut c_void,
        shutdown: Option<unsafe extern "C" fn() -> Status>,
    }

    // from nvml.h.
    macro_rules! lookup {
        ($session:expr, $name:literal, $signature:ty) => {{
            let ptr = dlsym($session.lib, concat!($name, "\0").as_ptr().cast());

            if ptr.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*mut c_void, $signature>(ptr))
            }
        }};
    }

    impl Drop for Session {
        fn drop(&mut self) {
            unsafe {
                if let Some(stop) = self.shutdown {
                    stop();
                }
                dlclose(self.lib);
            }
        }
    }

    impl Session {
        pub fn open() -> Option<Self> {
            // SAFETY: the handle stays alive until after the last NVML call.
            unsafe {
                let lib = dlopen(c"libnvidia-ml.so.1".as_ptr(), 2);
                if lib.is_null() {
                    return None;
                }

                let mut session = Self {
                    lib,
                    shutdown: None,
                };

                let init = lookup!(session, "nvmlInit_v2", unsafe extern "C" fn() -> Status)?;

                let stop = lookup!(session, "nvmlShutdown", unsafe extern "C" fn() -> Status)?;

                if init() != 0 {
                    return None;
                }

                session.shutdown = Some(stop);
                Some(session)
            }
        }

        pub fn read(&self) -> Option<Vec<Value>> {
            // SAFETY: pointers are used synchronously, with initialized output
            // storage matching the unversioned NVML memory and usage structs.
            unsafe {
                let count = lookup!(
                    self,
                    "nvmlDeviceGetCount_v2",
                    unsafe extern "C" fn(*mut u32) -> Status
                )?;

                let handle = lookup!(
                    self,
                    "nvmlDeviceGetHandleByIndex_v2",
                    unsafe extern "C" fn(u32, *mut Device) -> Status
                )?;

                let name = lookup!(
                    self,
                    "nvmlDeviceGetName",
                    unsafe extern "C" fn(Device, *mut c_char, u32) -> Status
                )?;

                let temp = lookup!(
                    self,
                    "nvmlDeviceGetTemperature",
                    unsafe extern "C" fn(Device, u32, *mut u32) -> Status
                )?;

                let usage = lookup!(
                    self,
                    "nvmlDeviceGetUtilizationRates",
                    unsafe extern "C" fn(Device, *mut Usage) -> Status
                )?;

                let memory = lookup!(
                    self,
                    "nvmlDeviceGetMemoryInfo",
                    unsafe extern "C" fn(Device, *mut Memory) -> Status
                )?;

                let draw = lookup!(self, "nvmlDeviceGetPowerUsage", Power);
                let enforced = lookup!(self, "nvmlDeviceGetEnforcedPowerLimit", Power);
                let configured = lookup!(self, "nvmlDeviceGetPowerManagementLimit", Power);

                let mut n = 0;

                if count(&mut n) != 0 || n == 0 {
                    return None;
                }

                let mut rows = Vec::new();

                for index in 0..n {
                    let mut device = std::ptr::null_mut();

                    if handle(index, &mut device) != 0 || device.is_null() {
                        return None;
                    }

                    let mut buf = [0 as c_char; 128];

                    let label = if name(device, buf.as_mut_ptr(), buf.len() as u32) == 0 {
                        buf[127] = 0;
                        CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
                    } else {
                        format!("NVIDIA GPU {index}")
                    };

                    let mut util = Usage::default();
                    let mut mem = Memory::default();
                    let mut degrees = 0;

                    let temperature = (temp(device, 0, &mut degrees) == 0).then_some(degrees);

                    let utilization =
                        (usage(device, &mut util) == 0 && util.gpu <= 100).then_some(util.gpu);

                    let valid =
                        memory(device, &mut mem) == 0 && mem.total > 0 && mem.used <= mem.total;

                    let mib = |bytes: u64| valid.then_some(bytes as f64 / 1048576.);

                    let watts = |query: Option<Power>| {
                        let mut mw = 0;
                        (query?(device, &mut mw) == 0).then_some(mw as f64 / 1000.)
                    };

                    let limit = watts(enforced)
                        .filter(|v| *v > 0.)
                        .or_else(|| watts(configured).filter(|v| *v > 0.));

                    rows.push(json!({
                        "source": "NVML",
                        "name": label,
                        "temp": temperature,
                        "load": utilization,
                        "used": mib(mem.used),
                        "total": mib(mem.total),
                        "power": watts(draw),
                        "limit": limit
                    }));
                }

                Some(rows)
            }
        }
    }
}

fn gpu_rows(out: &mut Vec<Item>, gpu: &Value) {
    out.push(Item::Note(txt(&gpu["name"]).into()));
    out.push(val("GPU utilization", &gpu["load"], "%", 0));

    for (name, key, limit, unit, precision) in [
        ("VRAM", "used", "total", "MiB", 0),
        ("Power", "power", "limit", "W", 1),
    ] {
        let reading = if !gpu[key].is_number() {
            "n/a".into()
        } else if gpu[limit].is_number() {
            format!(
                "{} / {} {unit}",
                fmt(&gpu[key], "", precision),
                fmt(&gpu[limit], "", 0)
            )
        } else {
            fmt(&gpu[key], &format!(" {unit}"), precision)
        };

        out.push(row(name, reading, 0));
    }
}

fn gpu_sample(session: &mut Option<nvml::Session>) -> Vec<Value> {
    if session.is_none() {
        *session = nvml::Session::open();
    }

    if let Some(mut devices) = session.as_ref().and_then(nvml::Session::read) {
        if devices.iter().any(|d| {
            d["temp"].is_null()
                || d["load"].is_null()
                || d["used"].is_null()
                || d["power"].is_null()
        }) {
            let fallback = nvidia();

            if fallback.len() == devices.len() {
                for (device, other) in devices.iter_mut().zip(fallback) {
                    if device["name"] != other["name"] {
                        continue;
                    }

                    for key in ["temp", "load", "used", "total", "power", "limit"] {
                        if device[key].is_null() && other[key].is_number() {
                            device[key] = other[key].clone();
                            device["source"] = json!("NVML + nvidia-smi");
                        }
                    }
                }
            }
        }

        return devices;
    }

    *session = None;
    nvidia()
}

fn collect(full: bool, session: &mut Option<nvml::Session>) -> Value {
    let mut disks = Vec::new();
    let mut batteries = Vec::new();
    let mut sensors = Vec::new();

    if full {
        for p in dirs("/sys/class/nvme") {
            let n = name(&p);
            let dev = format!("/dev/{n}");

            let j = Command::new("sudo")
                .args(["-n", "/usr/bin/smartctl", "-a", "-j", &dev])
                .output()
                .ok()
                .and_then(|o| serde_json::from_slice::<Value>(&o.stdout).ok())
                .unwrap_or(Value::Null);

            let s = &j["nvme_smart_health_information_log"];

            disks.push(json!({
                "id": read(p.join("serial"))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| n.clone()),
                "name": n,
                "model": read(p.join("model")),
                "smart": s,
                "writes": s["data_units_written"]
                    .as_f64()
                    .map(|v| v * 512000.0 / 1e12)
            }));
        }

        for p in dirs("/sys/class/power_supply") {
            if read(p.join("type")).as_deref() != Some("Battery") {
                continue;
            }

            let pair = num(p.join("energy_full"))
                .zip(num(p.join("energy_full_design")))
                .or_else(|| num(p.join("charge_full")).zip(num(p.join("charge_full_design"))));

            batteries.push(json!({
                "id": format!(
                    "{}:{}",
                    name(&p),
                    read(p.join("serial_number")).unwrap_or_default()
                ),
                "name": name(&p),
                "health": pair
                    .filter(|(_, d)| *d > 0.0)
                    .map(|(f, d)| 100.0 * f / d),
                "cycles": num(p.join("cycle_count")),
                "charge": num(p.join("capacity")),
                "status": read(p.join("status")),
                "limit": num(p.join("charge_control_end_threshold"))
            }));
        }
    }

    for p in dirs("/sys/class/hwmon") {
        let driver = read(p.join("name")).unwrap_or_default();

        let kind = match driver.as_str() {
            "coretemp" | "k10temp" | "zenpower" => "CPU",
            "amdgpu" | "nouveau" | "nvidia" => "GPU",
            "nvme" => "NVMe",
            _ => "Other",
        };

        for f in dirs(&p) {
            let n = name(&f);

            if n.starts_with("temp") && n.ends_with("_input") {
                if let Some(t) = num(&f) {
                    let prefix = n.trim_end_matches("_input");

                    sensors.push(json!({
                        "kind": kind,
                        "label": read(p.join(format!("{prefix}_label")))
                            .unwrap_or_else(|| format!("{driver}/{prefix}")),
                        "temp": t / 1000.0
                    }));
                }
            }
        }
    }

    let throttles: Vec<_> = dirs("/sys/devices/system/cpu")
        .into_iter()
        .filter_map(|p| {
            let n = name(&p);

            if !n
                .strip_prefix("cpu")
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            {
                return None;
            }

            num(p.join("thermal_throttle/core_throttle_count"))
        })
        .collect();

    let mut fans = Vec::new();

    for p in dirs("/sys/class/hwmon") {
        for f in dirs(&p) {
            let n = name(&f);

            if n.starts_with("fan") && n.ends_with("_input") {
                if let Some(v) = num(&f) {
                    fans.push(json!({
                        "label": format!(
                            "{} / {}",
                            read(p.join("name")).unwrap_or_default(),
                            n
                        ),
                        "rpm": v
                    }));
                }
            }
        }
    }

    let gpus = gpu_sample(session);

    for gpu in &gpus {
        if gpu["temp"].is_number() {
            sensors.push(json!({
                "kind": "GPU",
                "label": gpu["name"],
                "temp": gpu["temp"]
            }));
        }
    }

    json!({
        "gpus": gpus,
        "time": now(),
        "disks": disks,
        "batteries": batteries,
        "sensors": sensors,
        "throttle_max": throttles.into_iter().reduce(f64::max),
        "fans": fans
    })
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or(&[])
}

fn txt(v: &Value) -> &str {
    v.as_str().unwrap_or("n/a")
}

fn fmt(v: &Value, suffix: &str, precision: usize) -> String {
    v.as_f64()
        .map(|n| format!("{n:.precision$}{suffix}"))
        .unwrap_or_else(|| "n/a".into())
}

fn temp(v: &Value, kind: &str) -> Option<f64> {
    let a = arr(&v["sensors"])
        .iter()
        .filter(|s| s["kind"].as_str() == Some(kind))
        .filter_map(|s| s["temp"].as_f64());

    if kind == "NVMe" {
        a.chain(
            arr(&v["disks"])
                .iter()
                .filter_map(|d| d["smart"]["temperature"].as_f64()),
        )
        .reduce(f64::max)
    } else {
        a.reduce(f64::max)
    }
}

fn color(h: u32) -> Color {
    Color::new((h >> 16) as u8, (h >> 8) as u8, h as u8, 255)
}

#[derive(Clone, Copy)]
struct Theme {
    bg: Color,
    ink: Color,
    muted: Color,
    line: Color,
    ok: Color,
    warn: Color,
    bad: Color,
}

impl Theme {
    fn new(index: usize) -> Self {
        // LLM
        let a = match index {
            1 => [
                0xebe7da, 0x1c1b17, 0x706b60, 0xbdb8a6, 0x3d6b35, 0xa34516, 0xb52c26,
            ],
            2 => [
                0x181818, 0xe4e4ef, 0xa6a6b1, 0x484848, 0x73c936, 0xffdd33, 0xf43841,
            ],
            3 => [
                0x2e3440, 0xeceff4, 0xb8c4d8, 0x4c566a, 0xa3be8c, 0xebcb8b, 0xbf616a,
            ],
            _ => [
                0x191a18, 0xe8e4d8, 0xa5a397, 0x55564e, 0x9bc78b, 0xf1ae70, 0xf28c85,
            ],
        };

        Self {
            bg: color(a[0]),
            ink: color(a[1]),
            muted: color(a[2]),
            line: color(a[3]),
            ok: color(a[4]),
            warn: color(a[5]),
            bad: color(a[6]),
        }
    }
}

fn width(f: &Font, s: &str, size: i32) -> i32 {
    f.measure_text(s, size as f32, 0.5).x.ceil() as i32
}

fn fit(f: &Font, s: &str, max: i32, size: i32) -> String {
    if max < width(f, "...", size) {
        return String::new();
    }

    if width(f, s, size) <= max {
        return s.into();
    }

    let mut s = s.to_owned();

    while !s.is_empty() && width(f, &format!("{s}..."), size) > max {
        s.pop();
    }

    format!("{s}...")
}

fn text(d: &mut impl RaylibDraw, f: &Font, s: &str, x: i32, y: i32, size: i32, c: Color) {
    d.draw_text_ex(f, s, Vector2::new(x as f32, y as f32), size as f32, 0.5, c);
}

#[derive(Clone)]
enum Item {
    Heading(String),
    Device(String),
    Group(&'static str),
    Row(String, String, u8),
    Bar(f64, u8),
    Graph(String, Vec<f64>, Option<f64>),
    Note(String),
}

fn row(a: &str, b: impl Into<String>, level: u8) -> Item {
    Item::Row(a.into(), b.into(), level)
}

fn val(a: &str, b: &Value, s: &str, p: usize) -> Item {
    row(a, fmt(b, s, p), 0)
}

fn level(v: Option<f64>, limit: f64, low: bool) -> u8 {
    match v {
        None => 0,
        Some(v) if if low { v < limit } else { v >= limit } => 2,
        Some(_) => 1,
    }
}

fn shade(t: Theme, l: u8) -> Color {
    match l {
        1 => t.ok,
        2 => t.warn,
        3 => t.bad,
        _ => t.ink,
    }
}

fn baseline<'a>(
    history: &'a [Value],
    current: &Value,
    group: &str,
    id: &Value,
    min_age: u64,
) -> Option<(&'a Value, u64)> {
    let time = current["time"].as_u64()?;

    history
        .iter()
        .filter_map(|s| {
            let age = time.checked_sub(s["time"].as_u64()?)?;

            if age < min_age {
                return None;
            }

            let d = arr(&s[group]).iter().find(|d| &d["id"] == id)?;
            Some((d, age))
        })
        .last()
}

fn items(s: &Value, h: &[Value], samples: &[&Value], threshold: [i32; 3]) -> Vec<Item> {
    let mut out = vec![Item::Heading("01  STORAGE".into())];

    if arr(&s["disks"]).is_empty() {
        out.push(Item::Note("No NVMe controller detected".into()));
    }

    for d in arr(&s["disks"]) {
        let a = &d["smart"];

        out.push(Item::Device(format!(
            "{} / {}",
            txt(&d["name"]),
            txt(&d["model"])
        )));

        if a.is_null() {
            out.push(Item::Note(
                "SMART unavailable: check smartctl and device permissions".into(),
            ));
            continue;
        }

        let used = a["percentage_used"].as_f64();
        let l = level(used, threshold[2] as f64, false);

        out.push(row("Endurance used", fmt(&a["percentage_used"], "%", 0), l));

        if let Some(v) = used {
            out.push(Item::Bar(v, l));
        }

        out.push(val("Lifetime host writes", &d["writes"], " TB", 2));
        out.push(Item::Group("Health"));

        for (label, key, suffix) in [
            ("Spare capacity", "available_spare", "%"),
            ("Spare threshold", "available_spare_threshold", "%"),
            ("Power-on hours", "power_on_hours", " h"),
            ("Power cycles", "power_cycles", ""),
            ("Unsafe shutdowns", "unsafe_shutdowns", ""),
            ("Warning temperature time", "warning_temp_time", " min"),
            ("Critical temperature time", "critical_comp_time", " min"),
        ] {
            match key {
                "power_on_hours" => out.push(Item::Group("Usage")),
                "unsafe_shutdowns" => out.push(Item::Group("Diagnostics")),
                _ => {}
            }

            out.push(val(label, &a[key], suffix, 0));
        }

        for (label, key) in [
            ("Media errors", "media_errors"),
            ("Critical warning", "critical_warning"),
        ] {
            let v = a[key].as_u64();

            out.push(row(
                label,
                v.map(|v| {
                    if key == "critical_warning" {
                        format!("0x{v:02x}")
                    } else {
                        v.to_string()
                    }
                })
                .unwrap_or_else(|| "n/a".into()),
                match v {
                    Some(0) => 1,
                    Some(_) => 3,
                    None => 0,
                },
            ));
        }

        out.push(Item::Group("Write trend"));

        if let Some((old, age)) = baseline(h, s, "disks", &d["id"], 86400) {
            if let Some((new, old)) = d["writes"].as_f64().zip(old["writes"].as_f64()) {
                if new >= old {
                    out.push(row(
                        "Observed write rate",
                        format!("{:.1} GB/day", (new - old) * 1000.0 * 86400.0 / age as f64),
                        0,
                    ));
                }
            }
        } else {
            out.push(Item::Note(
                "Write trend needs at least 24h of history".into(),
            ));
        }
    }

    out.push(Item::Heading("02  BATTERY".into()));

    if arr(&s["batteries"]).is_empty() {
        out.push(Item::Note("No battery detected".into()));
    }

    for b in arr(&s["batteries"]) {
        out.push(Item::Device(txt(&b["name"]).into()));

        let v = b["health"].as_f64();
        let l = level(v, threshold[1] as f64, true);

        out.push(row("Capacity retained", fmt(&b["health"], "%", 1), l));

        if let Some(v) = v {
            out.push(Item::Bar(v, l));
        }

        out.push(Item::Group("Charging"));
        out.push(val("Current charge", &b["charge"], "%", 0));

        if let Some(v) = b["charge"].as_f64() {
            out.push(Item::Bar(v, 0));
        }

        out.push(row("Status", txt(&b["status"]), 0));
        out.push(val("Charge limit", &b["limit"], "%", 0));
        out.push(Item::Group("Wear history"));
        out.push(val("Charge cycles", &b["cycles"], "", 0));

        let trend: Vec<_> = h
            .iter()
            .rev()
            .take_while(|sample| {
                snapshot_time(s).saturating_sub(snapshot_time(sample)) <= 30 * 86400
            })
            .filter_map(|sample| {
                arr(&sample["batteries"])
                    .iter()
                    .find(|old| old["id"] == b["id"])?["health"]
                    .as_f64()
            })
            .collect();

        if trend.len() >= 2 {
            let peak = trend.iter().copied().reduce(f64::max);

            out.push(Item::Note("Capacity retained / last 30 days".into()));

            out.push(Item::Graph(
                "Battery".into(),
                trend.into_iter().rev().collect(),
                peak,
            ));
        }

        if let Some((old, age)) = baseline(h, s, "batteries", &b["id"], 7 * 86400) {
            if let Some((a, b)) = v.zip(old["health"].as_f64()) {
                out.push(row(
                    "Capacity change",
                    format!("{:+.2} pt / {:.0} days", a - b, age as f64 / 86400.0),
                    0,
                ));
            }
        } else {
            out.push(Item::Note(
                "Capacity trend needs at least 7 days of history".into(),
            ));
        }
    }

    out.push(Item::Heading("03  THERMALS".into()));

    for kind in ["CPU", "NVMe", "GPU"] {
        let current = temp(s, kind);

        out.push(row(
            kind,
            current
                .map(|v| format!("{v:.0} C"))
                .unwrap_or_else(|| "n/a".into()),
            level(
                current,
                if kind == "NVMe" {
                    70.0
                } else if kind == "CPU" {
                    threshold[0] as f64
                } else {
                    85.0
                },
                false,
            ),
        ));

        {
            let series: Vec<_> = samples.iter().filter_map(|v| temp(v, kind)).collect();

            if !series.is_empty() {
                let min = series.iter().copied().fold(f64::INFINITY, f64::min);

                let max = series.iter().copied().fold(f64::NEG_INFINITY, f64::max);

                let avg = series.iter().sum::<f64>() / series.len() as f64;

                out.push(Item::Note(format!(
                    "Min {min:.0} C    Avg {avg:.1} C    Max {max:.0} C"
                )));
            }

            let peak = series.iter().copied().reduce(f64::max);

            out.push(Item::Graph(kind.into(), series, peak));
        }
    }

    if s["gpus"].as_array().is_some_and(Vec::is_empty) && temp(s, "GPU").is_none() {
        out.push(Item::Note("GPU readings unavailable".into()));
    }

    for gpu in arr(&s["gpus"]) {
        out.push(Item::Group("NVIDIA"));
        gpu_rows(&mut out, gpu);
        out.push(row("Data source", txt(&gpu["source"]), 0));
    }

    {
        out.push(Item::Group("Cooling & throttling"));

        out.push(val(
            "Max per-core throttle count",
            &s["throttle_max"],
            "",
            0,
        ));

        for fan in arr(&s["fans"]) {
            out.push(val(txt(&fan["label"]), &fan["rpm"], " RPM", 0));
        }

        out.push(Item::Note(
            "Temperatures and throttle counts are stress indicators, not wear percentages.".into(),
        ));
    }

    out.push(Item::Heading("04  ALERTS".into()));

    let mut notes = 0;

    for d in arr(&s["disks"]) {
        let a = &d["smart"];

        if a.is_null() {
            out.push(Item::Note(format!(
                "{}: SMART data missing",
                txt(&d["name"])
            )));
            notes += 1;
        } else if a["critical_warning"].as_u64().unwrap_or(0) > 0
            || a["media_errors"].as_u64().unwrap_or(0) > 0
        {
            out.push(row(
                "Storage integrity",
                format!("{}: investigate / back up", txt(&d["name"])),
                3,
            ));
            notes += 1;
        }

        if a["percentage_used"]
            .as_f64()
            .is_some_and(|v| v >= threshold[2] as f64)
        {
            out.push(row("SSD endurance", "Warning threshold reached", 2));
            notes += 1;
        }
    }

    for b in arr(&s["batteries"]) {
        if b["health"]
            .as_f64()
            .is_some_and(|v| v < threshold[1] as f64)
        {
            out.push(row("Battery", "Capacity below threshold", 2));
            notes += 1;
        }
    }

    if temp(s, "CPU").is_some_and(|v| v >= threshold[0] as f64) {
        out.push(row("CPU", "Temperature above threshold", 2));
        notes += 1;
    }

    for (kind, limit) in [("GPU", 85.), ("NVMe", 70.)] {
        if temp(s, kind).is_some_and(|v| v >= limit) {
            out.push(row(kind, format!("Temperature at or above {limit} C"), 2));
            notes += 1;
        }
    }

    let first = out
        .iter()
        .rposition(|v| matches!(v, Item::Heading(_)))
        .unwrap()
        + 1;

    let mut issues = out.split_off(first);

    issues.sort_by_key(|v| match v {
        Item::Row(_, _, 3) => 0,
        Item::Row(..) => 1,
        _ => 2,
    });

    for issue in issues {
        let (group, action) = match &issue {
            Item::Row(_, _, 3) => (
                "Critical",
                "Back up the drive and inspect SMART diagnostics.",
            ),
            Item::Row(k, ..) if k == "Battery" => (
                "Battery health",
                "Check retained capacity and charge cycles in Battery.",
            ),
            Item::Row(k, ..) if k == "SSD endurance" => (
                "Drive wear",
                "Review lifetime writes and spare capacity in Storage.",
            ),
            Item::Row(..) => (
                "Temperature",
                "Check sustained temperatures and fan speeds in Thermals.",
            ),
            _ => (
                "Missing data",
                "Check smartctl availability and drive permissions.",
            ),
        };

        out.extend([Item::Group(group), issue, Item::Note(action.into())]);
    }

    if notes == 0 {
        out.push(Item::Note(
            "No configured alerts in available readings".into(),
        ));
    }

    out.push(Item::Group("Monitoring"));
    out.push(row("History samples", h.len().to_string(), 0));

    out
}

fn height(i: &Item) -> i32 {
    match i {
        Item::Heading(_) => 42,
        Item::Group(_) | Item::Device(_) => 34,
        Item::Row(..) => 26,
        Item::Graph(..) => 84,
        Item::Bar(..) => 20,
        _ => 25,
    }
}

fn draw_item(
    meter: f32,
    d: &mut impl RaylibDraw,
    f: &Font,
    t: Theme,
    i: &Item,
    x: i32,
    y: i32,
    w: i32,
) {
    match i {
        Item::Heading(s) => {
            text(d, f, s, x, y + 15, 20, t.ink);
        }
        Item::Device(name) => {
            text(d, f, &fit(f, name, w, 17), x, y + 7, 17, t.ink);
        }
        Item::Group(s) => {
            text(d, f, s, x, y + 11, 16, t.ink);
        }
        Item::Note(s) => {
            text(d, f, &fit(f, s, w, 15), x, y + 3, 15, t.muted);
        }
        Item::Row(a, b, l) => {
            let b = fit(f, b, w / 2, 17);
            let bw = width(f, &b, 17);
            let a = fit(f, a, w - bw - 20, 17);

            text(d, f, &a, x, y + 2, 17, t.muted);
            text(d, f, &b, x + w - bw, y + 2, 17, shade(t, *l));
        }
        Item::Bar(v, l) => {
            let bw = (w / 20).max(1);

            for k in 0..20 {
                d.draw_rectangle(
                    x + k * bw,
                    y + 3,
                    (bw - 3).max(1),
                    9,
                    if (k as f64 + 0.5) * 5.0 <= *v * meter as f64 {
                        shade(t, *l)
                    } else {
                        t.line
                    },
                );
            }
        }
        Item::Graph(kind, a, peak) => {
            if a.len() < 2 {
                text(d, f, "Not enough recorded samples", x, y + 6, 14, t.muted);
            } else {
                let low = a.iter().copied().reduce(f64::min).unwrap_or(0.0);
                let high = peak.unwrap_or(low);
                let graph_w = (w - 155).max(20);
                let n = a.len().min(graph_w as usize);
                let mut previous = None;

                for k in 0..n {
                    let start = k * a.len() / n;
                    let end = (k + 1) * a.len() / n;

                    let v = a[start..end]
                        .iter()
                        .copied()
                        .reduce(f64::max)
                        .unwrap_or(low);

                    let bh = (3.0 + 54.0 * (v - low) / (high - low).max(1.0)) as i32;

                    let xx = x + k as i32 * (graph_w - 1) / (n as i32 - 1);

                    let point = Vector2::new(xx as f32, (y + 64 - bh) as f32);

                    if let Some(last) = previous {
                        d.draw_line_ex(last, point, 2.0, t.ink);
                    }

                    previous = Some(point);
                }

                text(
                    d,
                    f,
                    &if kind == "Battery" {
                        format!("{low:.1}-{high:.1}%")
                    } else {
                        format!("{low:.0}-{high:.0} C")
                    },
                    x + graph_w + 12,
                    y + 12,
                    15,
                    t.muted,
                );
            }
        }
    }
}

fn button(
    d: &mut impl RaylibDraw,
    f: &Font,
    t: Theme,
    s: &str,
    x: i32,
    y: i32,
    mouse: Vector2,
    click: bool,
) -> bool {
    let w = width(f, s, 16) + 16;

    let hover = mouse.x >= x as f32
        && mouse.x < (x + w) as f32
        && mouse.y >= y as f32
        && mouse.y < (y + 27) as f32;

    if hover {
        d.draw_rectangle(x, y, w, 27, Color::new(t.ink.r, t.ink.g, t.ink.b, 32));
    }

    text(d, f, s, x + 8, y + 5, 16, t.ink);

    hover && click
}

fn layout(w: i32, h: i32, section: usize) -> (i32, i32, i32, bool, i32, i32) {
    let margin = 20.max((w - 1540) / 2);
    let span = w - 2 * margin;

    let bottom = h - if span < 1080 { 82 } else { 48 };
    let split = section == 0 && span >= 800;
    let col = if section == 0 { span } else { span.min(940) };
    let left = (w - col) / 2;

    (margin, span, bottom, split, col, left)
}

#[derive(Default)]
struct Overview {
    cards: Vec<(String, String, u8, Option<f64>)>,
    side: Vec<Item>,
    traces: [Vec<(u64, f64)>; 3],
    end: u64,
    range: u64,
}

impl Overview {
    fn new(s: &Value, h: &[&Value], range: u64, limits: [i32; 3]) -> Self {
        let end = s["time"].as_u64().unwrap_or_else(now);

        let mut view = Self {
            end,
            range,
            ..Self::default()
        };

        // Summarize the most worn drive and lowest retained battery
        // capacity.
        let disk = arr(&s["disks"])
            .iter()
            .max_by(|a, b| {
                a["smart"]["percentage_used"]
                    .as_f64()
                    .partial_cmp(&b["smart"]["percentage_used"].as_f64())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(&Value::Null);

        let battery = arr(&s["batteries"])
            .iter()
            .min_by(|a, b| {
                a["health"]
                    .as_f64()
                    .unwrap_or(f64::INFINITY)
                    .total_cmp(&b["health"].as_f64().unwrap_or(f64::INFINITY))
            })
            .unwrap_or(&Value::Null);

        let used = &disk["smart"]["percentage_used"];
        let health = &battery["health"];

        let gpu = arr(&s["gpus"])
            .iter()
            .max_by_key(|g| g["temp"].as_f64().unwrap_or(-1.) as i32)
            .unwrap_or(&Value::Null);

        let cpu = temp(s, "CPU");
        let gpu_temp = temp(s, "GPU");

        let degrees = |v: Option<f64>| v.map_or("n/a".into(), |n| format!("{n:.0} C"));

        view.cards = vec![
            (
                fmt(used, "%", 0),
                if disk["writes"].is_number() {
                    fmt(&disk["writes"], " TB written", 2)
                } else {
                    "Endurance used".into()
                },
                level(used.as_f64(), limits[2] as f64, false),
                used.as_f64(),
            ),
            (
                fmt(health, "%", 1),
                "Capacity retained".into(),
                level(health.as_f64(), limits[1] as f64, true),
                health.as_f64(),
            ),
            (
                degrees(cpu),
                format!("Limit {} C", limits[0]),
                level(cpu, limits[0] as f64, false),
                cpu,
            ),
            (
                degrees(gpu_temp),
                format!("{} utilization", fmt(&gpu["load"], "%", 0)),
                level(gpu_temp, 85., false),
                gpu_temp,
            ),
        ];

        view.side.push(Item::Heading("GPU".into()));

        if gpu.is_null() {
            view.side
                .push(Item::Note("NVIDIA readings unavailable".into()));
        } else {
            gpu_rows(&mut view.side, gpu);
        }

        view.side.push(Item::Heading("BATTERY".into()));

        if battery.is_null() {
            view.side.push(Item::Note("No battery detected".into()));
        } else {
            view.side.extend([
                val("Charge", &battery["charge"], "%", 0),
                row("Status", txt(&battery["status"]), 0),
                val("Cycles", &battery["cycles"], "", 0),
                row("Health threshold", format!("{}%", limits[1]), 0),
            ]);
        }

        if !disk.is_null() {
            view.side.extend([
                Item::Heading("STORAGE".into()),
                val("Power-on hours", &disk["smart"]["power_on_hours"], " h", 0),
                val("Spare capacity", &disk["smart"]["available_spare"], "%", 0),
                val("Media errors", &disk["smart"]["media_errors"], "", 0),
            ]);
        }

        for sample in h.iter().copied().chain(std::iter::once(s)) {
            let Some(time) = sample["time"].as_u64() else {
                continue;
            };

            if time > end || end - time > range {
                continue;
            }

            for (i, kind) in ["CPU", "GPU", "NVMe"].iter().enumerate() {
                if let Some(v) = temp(sample, kind) {
                    let points = &mut view.traces[i];

                    if points.last().is_some_and(|p| p.0 == time) {
                        points.pop();
                    }

                    points.push((time, v));
                }
            }
        }

        view
    }

    fn window(&self) -> u64 {
        let start = self
            .traces
            .iter()
            .filter_map(|v| v.first().map(|p| p.0))
            .min()
            .unwrap_or(self.end);

        self.end.saturating_sub(start).max(20).min(self.range)
    }

    fn draw(
        &self,
        d: &mut impl RaylibDraw,
        f: &Font,
        t: Theme,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        split: bool,
        meter: f32,
        focus: usize,
        mouse: Vector2,
        click: bool,
        show: &mut [bool; 3],
        animated: &[f32; 4],
        motion: f32,
    ) -> Option<usize> {
        let mut target = None;

        let cool = if t.bg.r > 180 {
            color(0x226078)
        } else {
            color(0x90bfce)
        };

        let colors = [t.ink, cool, t.ok];
        let step = (w + 16) / 4;

        for (i, (value, caption, l, _)) in self.cards.iter().enumerate() {
            let xx = x + i as i32 * step;
            let cw = step - 16;

            let over = mouse.x >= xx as f32
                && mouse.x < (xx + cw) as f32
                && mouse.y >= y as f32
                && mouse.y < (y + 130) as f32;

            if over && click {
                target = Some((i + 1).min(3));
            }

            if over || focus == i {
                d.draw_rectangle(
                    xx,
                    y + 3,
                    cw,
                    124,
                    Color::new(t.ink.r, t.ink.g, t.ink.b, 16),
                );
            }

            let c = if *l >= 2 || i < 2 {
                shade(t, *l)
            } else if i == 3 {
                cool
            } else {
                t.ink
            };

            text(
                d,
                f,
                [
                    "SSD wear",
                    "Battery health",
                    "CPU temperature",
                    "GPU temperature",
                ][i],
                xx,
                y + 10,
                16,
                t.muted,
            );

            text(d, f, value, xx, y + 32, 34, c);

            for j in 0..20 {
                let left = xx + j * cw / 20;
                let width = xx + (j + 1) * cw / 20 - left - 2;

                d.draw_rectangle(left, y + 78, width, 6, t.line);

                let fill = (animated[i] * meter / 5. - j as f32).clamp(0., 1.);

                if fill > 0. {
                    d.draw_rectangle(left, y + 78, (width as f32 * fill).round() as i32, 6, c);
                }
            }

            text(d, f, &fit(f, caption, cw, 15), xx, y + 94, 15, t.muted);
        }

        let start = y + 133;
        d.draw_line(x, start, x + w, start, t.line);

        let chart = if split { w * 60 / 100 - 20 } else { w };
        let ch = if split { h - 133 } else { 310 };

        text(d, f, "TEMPERATURE HISTORY", x, start + 16, 19, t.ink);

        let window = self.window();

        let period = match self.range {
            120 => "Live / 2s",
            3600 => "1h",
            86400 => "24h",
            _ => "7d",
        };

        text(
            d,
            f,
            period,
            x + chart - width(f, period, 16),
            start + 18,
            16,
            t.muted,
        );

        let mut lx = x;

        for i in 0..3 {
            let label = format!(
                "{} {}",
                if show[i] { "[x]" } else { "[ ]" },
                ["CPU", "GPU", "SSD"][i]
            );

            let mut theme = t;
            theme.ink = if show[i] { colors[i] } else { t.muted };

            if button(d, f, theme, &label, lx, start + 47, mouse, click) {
                show[i] = !show[i];
            }

            lx += 104;
        }

        let base = start + ch - 43;
        let plot_height = ch - 140;
        let left = x + 44;
        let width_px = chart - 54;

        let mut low = 30.0f64;
        let mut high = 70.0f64;

        for (_, v) in self.traces.iter().flatten() {
            low = low.min((v / 10.).floor() * 10.);
            high = high.max((v / 10.).ceil() * 10.);
        }

        for j in 0..=4 {
            let yy = base - plot_height * j / 4;

            text(
                d,
                f,
                &format!("{:.0} C", low + (high - low) * j as f64 / 4.),
                x,
                yy - 8,
                14,
                t.muted,
            );

            for dx in (0..width_px).step_by(8) {
                d.draw_line(left + dx, yy, left + dx + 3, yy, t.line);
            }
        }

        for j in 0..=4 {
            let seconds = window * (4 - j) / 4;
            let label = &time_label(seconds);
            let ww = width(f, label, 14);

            text(
                d,
                f,
                label,
                (left + width_px * j as i32 / 4 - ww / 2).clamp(left, x + chart - ww),
                base + 13,
                14,
                t.muted,
            );
        }

        let mut enough = false;

        for (i, points) in self.traces.iter().enumerate() {
            if !show[i] {
                continue;
            }

            let mut prev: Option<(u64, Vector2)> = None;

            for &(time, v) in points {
                let point = Vector2::new(
                    left as f32
                        + width_px as f32
                            * (1. - ((self.end - time) as f32 + motion) / (window as f32 + 2.)),
                    base as f32 - plot_height as f32 * ((v - low) / (high - low)) as f32,
                );

                if let Some((last, p)) = prev {
                    if time.saturating_sub(last) <= 600 {
                        d.draw_line_ex(p, point, 2., colors[i]);
                        enough = true;
                    } else {
                        d.draw_circle_v(p, 2., colors[i]);
                    }
                }

                prev = Some((time, point));
            }

            if let Some((_, p)) = prev {
                d.draw_circle_v(p, 3., colors[i]);
            }
        }

        if !enough {
            let msg = if show.iter().any(|v| *v) {
                "Waiting for temperature history"
            } else {
                "Select a sensor above"
            };

            let xx = left + (width_px - width(f, msg, 16)) / 2;

            d.draw_rectangle(
                xx - 6,
                base - plot_height / 2 - 13,
                width(f, msg, 16) + 12,
                26,
                t.bg,
            );

            text(d, f, msg, xx, base - plot_height / 2 - 9, 16, t.muted);
        }

        let sx = if split { x + chart + 40 } else { x };
        let mut sy = if split { start } else { start + ch };

        if split {
            d.draw_line(sx - 20, start + 14, sx - 20, y + h - 14, t.line);
        } else {
            d.draw_line(x, sy, x + w, sy, t.line);
        }

        let extra = if split { 3 } else { 0 };

        for item in &self.side {
            draw_item(meter, d, f, t, item, sx, sy, x + w - sx);
            sy += height(item) + extra;
        }

        target
    }
}

fn snapshot_time(s: &Value) -> u64 {
    s["time"].as_u64().unwrap_or(0)
}

fn notice_alpha(age: f32) -> f32 {
    (age / 0.15).min((3.55 - age) / 0.4).clamp(0., 1.)
}

fn time_label(seconds: u64) -> String {
    match seconds {
        0 => "Now".into(),
        1..=119 => format!("-{seconds}s"),
        120..=7199 => {
            format!("-{:.1}m", seconds as f32 / 60.)
        }
        _ => format!("-{:.1}h", seconds as f32 / 3600.),
    }
}

type Placement<'a> = (&'a Item, i32, i32, i32);

fn detail_layout(items: &[Item], section: usize, width: i32) -> (Vec<Placement<'_>>, i32) {
    let mut rows = Vec::new();
    let split = section != 4 && width >= 800;
    let column = if split { (width - 40) / 2 } else { width };
    let mut y = [0; 2];
    let mut lane = 0;

    for item in items {
        if matches!(item, Item::Heading(_)) {
            rows.push((item, 0, 0, width));
            y = [height(item); 2];
            continue;
        }

        if matches!(item, Item::Device(_)) {
            let top = y[0].max(y[1]) + 6;
            rows.push((item, 0, top, width));
            y = [top + height(item); 2];
            lane = 0;
            continue;
        }

        if split {
            match item {
                Item::Group("Diagnostics" | "Charging" | "NVIDIA" | "Cooling & throttling") => {
                    lane = 1
                }
                Item::Group("Usage" | "Health") => lane = 0,
                Item::Group("Write trend") => lane = 0,
                Item::Group("Wear history") => lane = 0,
                _ => {}
            }
        }

        rows.push((item, lane as i32 * (column + 40), y[lane], column));

        y[lane] += height(item);
    }

    (rows, y[0].max(y[1]) + 16)
}

fn group_items(groups: &mut [Vec<Item>; 4], list: Vec<Item>) {
    groups.iter_mut().for_each(Vec::clear);

    let mut index = 0;

    for item in list {
        if matches!(item, Item::Heading(_)) && !groups[index].is_empty() {
            index += 1;
        }

        groups[index].push(item);
    }
}

fn main() {
    let root = data_dir();
    let history_path = root.join("history.json");
    let settings_path = root.join("settings.json");

    let cfg = load(&settings_path);

    let mut theme = cfg["theme"]
        .as_u64()
        .filter(|i| *i < 4)
        .map(|i| i as usize)
        .unwrap_or_else(|| usize::from(!cfg["dark"].as_bool().unwrap_or(false)));

    let themes = ["Dark", "Light", "Gruber Darker", "Nord"];

    let mut thresholds = [85, 80, 80];

    for (i, v) in arr(&cfg["thresholds"]).iter().take(3).enumerate() {
        if let Some(n) = v.as_i64() {
            thresholds[i] = n.clamp(50, 100) as i32;
        }
    }

    let mut history = arr(&load(&history_path)).to_vec();
    history.sort_by_key(|v| v["time"].as_u64().unwrap_or(0));

    let mut current = Value::Null;

    let (mut rl, th) = raylib::init()
        .size(1000, 850)
        .resizable()
        .title("w&r")
        .build();

    rl.set_target_fps(60);
    rl.set_window_min_size(640, 540);

    let font = rl
        .load_font_from_memory(
            &th,
            ".ttf",
            include_bytes!("../Iosevka-Nerd-Font-Complete.ttf"),
            24,
            None,
        )
        .expect("Iosevka font");

    let raw: &raylib::ffi::Font = font.as_ref();

    unsafe {
        raylib::ffi::SetTextureFilter(
            raw.texture,
            raylib::ffi::TextureFilter::TEXTURE_FILTER_BILINEAR as i32,
        );
    }

    let (req, work) = mpsc::channel::<bool>();
    let (tx, rx) = mpsc::channel();

    thread::spawn(move || {
        let mut session = None;

        while let Ok(full) = work.recv() {
            if tx.send((full, collect(full, &mut session))).is_err() {
                break;
            }
        }
    });

    let _ = req.send(true);

    let mut live = std::collections::VecDeque::new();
    let mut poll = Instant::now();
    let mut received = Instant::now();
    let mut animated = [0f32; 4];
    let mut queued = false;
    let mut toast = String::new();
    let mut shown = Instant::now();

    rl.set_exit_key(None);

    let mut pending = true;
    let mut last = Instant::now();
    let mut paused = false;
    let mut interval = 1usize;

    let intervals = [10, 30, 60, 300];
    let ranges = [120, 3600, 86400, 604800];

    let mut range = 0usize;
    let mut scroll = 0i32;
    let mut message = String::new();
    let mut section = 0usize;

    use KeyboardKey::*;

    let mut focus = usize::MAX;
    let mut help = false;
    let mut entry = 0.0f32;
    let mut meter = 0.0f32;
    let mut overview = Overview::default();
    let mut show = [true; 3];
    let mut groups: [Vec<Item>; 4] = Default::default();
    let mut cached = None;

    while !rl.window_should_close() {
        if let Ok((full, mut s)) = rx.try_recv() {
            received = Instant::now();

            if !full {
                for k in ["disks", "batteries"] {
                    s[k] = current[k].take();
                }
            }

            cached = None;
            current = s;
            pending = false;

            if full {
                last = Instant::now();
            }

            let stamp_live = snapshot_time(&current);

            live.push_back(json!({
                "time": stamp_live,
                "sensors": (
                    ["CPU", "GPU", "NVMe"].map(|kind| {
                        json!({"kind": kind, "temp": temp(&current, kind)})
                    })
                )
            }));

            while live
                .front()
                .is_some_and(|v| stamp_live.saturating_sub(snapshot_time(v)) > 3600)
                || live.len() > 2000
            {
                live.pop_front();
            }

            let stamp = current["time"].as_u64().unwrap_or(0);

            if full
                && history
                    .last()
                    .and_then(|v| v["time"].as_u64())
                    .map_or(true, |v| stamp.saturating_sub(v) >= 60)
            {
                history.push(current.clone());

                history.retain(|v| {
                    v["time"].as_u64().unwrap_or(0) >= stamp.saturating_sub(90 * 86400)
                });

                if let Err(e) = save(&history_path, &json!(history)) {
                    message = format!("History save failed: {e}");
                }
            }
        }

        let key = |k| rl.is_key_pressed(k);

        if key(KEY_Q) {
            break;
        }

        if key(KEY_ESCAPE) {
            help = false;
            toast.clear();
        }

        if key(KEY_SLASH) {
            help = !help;
        }

        let shift = rl.is_key_down(KEY_LEFT_SHIFT) || rl.is_key_down(KEY_RIGHT_SHIFT);

        let mut refresh = !help && key(KEY_R);
        let mut export = !help && key(KEY_E);
        let mut copy = !help && key(KEY_C);
        let mut changed = false;
        let mut next = section;

        let mut cycle_theme = false;

        let bounds = [(60, 100), (50, 95), (50, 100)];

        if !help {
            for (i, k) in [KEY_ONE, KEY_TWO, KEY_THREE, KEY_FOUR, KEY_FIVE]
                .iter()
                .enumerate()
            {
                if key(*k) {
                    next = i;
                }
            }

            if key(KEY_TAB) {
                next = 0;
                scroll = 0;

                focus = if focus > 3 {
                    if shift { 3 } else { 0 }
                } else {
                    (focus + if shift { 3 } else { 1 }) % 4
                };
            }

            if key(KEY_ENTER) {
                next = if section != 0 {
                    0
                } else {
                    match focus {
                        1 => 2,
                        2 | 3 => 3,
                        _ => 1,
                    }
                };
            }

            if section == 0 {
                for (i, k) in [KEY_F1, KEY_F2, KEY_F3].iter().enumerate() {
                    if key(*k) {
                        show[i] = !show[i];
                    }
                }
            }

            cycle_theme = key(KEY_D);

            if key(KEY_P) || key(KEY_SPACE) {
                paused = !paused;
            }

            if key(KEY_T) {
                interval = (interval + 1) % 4;
            }

            if key(KEY_H) {
                range = (range + 1) % 3;
            }

            for (i, k) in [KEY_U, KEY_B, KEY_S].iter().enumerate() {
                if key(*k) {
                    thresholds[i] = (thresholds[i] + if shift { -1 } else { 1 })
                        .clamp(bounds[i].0, bounds[i].1);

                    changed = true;
                }
            }
        }

        let w = rl.get_screen_width();
        let h = rl.get_screen_height();
        let dt = rl.get_frame_time().min(0.05);
        let mouse = rl.get_mouse_position();

        let pressed = rl.is_mouse_button_pressed(MouseButton::MOUSE_BUTTON_LEFT);

        let click = pressed && !help;
        let t = Theme::new(theme);
        let top = 100;

        let (margin, span, bottom, split, col, left) = layout(w, h, section);

        if cached != Some((range, thresholds)) {
            let cutoff = snapshot_time(&current).saturating_sub(ranges[range]);

            let recent = live.front().map(snapshot_time).unwrap_or(u64::MAX);

            let mut samples = history[history.partition_point(|s| snapshot_time(s) < cutoff)..]
                .iter()
                .filter(|s| snapshot_time(s) < recent)
                .collect::<Vec<_>>();

            samples.extend(live.iter().filter(|s| snapshot_time(s) >= cutoff));

            overview = Overview::new(&current, &samples, ranges[range], thresholds);

            group_items(&mut groups, items(&current, &history, &samples, thresholds));

            cached = Some((range, thresholds));
        }

        for (i, card) in overview.cards.iter().enumerate() {
            animated[i] +=
                (card.3.unwrap_or_default() as f32 - animated[i]) * (1. - (-12. * dt).exp());
        }

        entry = (entry + dt * 5.0).min(1.0);

        if !current.is_null() {
            meter = (meter + dt * 2.0).min(1.0);
        }

        let ease = |v: f32| v * v * (3.0 - 2.0 * v);

        let total = if section == 0 {
            if split {
                (bottom - top).min(680).max(
                    150 + overview
                        .side
                        .iter()
                        .map(|item| height(item) + 3)
                        .sum::<i32>(),
                )
            } else {
                460 + overview.side.iter().map(height).sum::<i32>()
            }
        } else {
            detail_layout(&groups[section - 1], section, col).1
        };

        let max_scroll = (total - (bottom - top)).max(0);

        if !help {
            scroll -= (rl.get_mouse_wheel_move() * 55.0) as i32;

            if rl.is_key_down(KEY_J) || rl.is_key_down(KEY_DOWN) {
                scroll += 7;
            }

            if rl.is_key_down(KEY_K) || rl.is_key_down(KEY_UP) {
                scroll -= 7;
            }
        }

        scroll = scroll.clamp(0, max_scroll);

        let offset = top - scroll + ((1.0 - ease(entry)) * 14.0) as i32;

        {
            let mut d = rl.begin_drawing(&th);
            d.clear_background(t.bg);

            text(&mut d, &font, "w&r", margin, 14, 30, t.ink);

            let status = if current.is_null() {
                "Collecting...".into()
            } else if paused {
                "Paused".into()
            } else {
                format!("Sensors {}s ago", received.elapsed().as_secs())
            };

            text(&mut d, &font, &status, margin + 75, 24, 15, t.muted);

            let theme_label = format!("{} [D]", themes[theme]);

            let theme_x = w - margin - width(&font, &theme_label, 16) - 16;

            cycle_theme |= button(&mut d, &font, t, &theme_label, theme_x, 15, mouse, click);

            if button(
                &mut d,
                &font,
                t,
                "Keys [?]",
                theme_x - 100,
                15,
                mouse,
                click,
            ) {
                help = true;
            }

            let mut x = margin;

            for (i, label) in [
                "1 Overview",
                "2 Storage",
                "3 Battery",
                "4 Thermals",
                "5 Alerts",
            ]
            .iter()
            .enumerate()
            {
                let bw = width(&font, label, 16) + 16;

                if section == i {
                    d.draw_rectangle(x, 56, bw, 27, Color::new(t.ink.r, t.ink.g, t.ink.b, 35));
                }

                if button(&mut d, &font, t, label, x, 56, mouse, click) {
                    next = i;
                }

                x += bw + 6;
            }

            d.draw_line(margin, 95, w - margin, 95, t.line);

            {
                let mut clip = d.begin_scissor_mode(margin, top, span, bottom - top);

                if section == 0 {
                    let inside = mouse.y >= top as f32 && mouse.y < bottom as f32;

                    if let Some(tab) = overview.draw(
                        &mut clip,
                        &font,
                        t,
                        left,
                        offset,
                        col,
                        total,
                        split,
                        ease(meter),
                        focus,
                        mouse,
                        click && inside,
                        &mut show,
                        &animated,
                        if paused {
                            0.
                        } else {
                            received.elapsed().as_secs_f32().min(2.)
                        },
                    ) {
                        next = tab;
                    }
                } else {
                    for (item, x, y, width) in detail_layout(&groups[section - 1], section, col).0 {
                        let y = y + offset;

                        if y + height(item) > top && y < bottom {
                            draw_item(ease(meter), &mut clip, &font, t, item, left + x, y, width);
                        }
                    }
                }
            }

            if max_scroll > 0 {
                let track = bottom - top;
                let thumb = (track * track / total).max(20);

                d.draw_rectangle(
                    w - 9,
                    top + (track - thumb) * scroll / max_scroll,
                    3,
                    thumb,
                    t.muted,
                );
            }

            d.draw_line(margin, bottom, w - margin, bottom, t.line);

            let y = bottom + 9;
            let mut x = margin;

            for (i, label) in [
                "Refresh [R]",
                "Export [E]",
                "Copy [C]",
                if paused { "Resume [P]" } else { "Pause [P]" },
                &format!(
                    "{}{}s [T]",
                    if span >= 760 { "Interval " } else { "" },
                    intervals[interval]
                ),
                &format!(
                    "{}{} [H]",
                    if span >= 760 { "Range " } else { "" },
                    ["Live", "1h", "24h", "7d"][range]
                ),
            ]
            .iter()
            .enumerate()
            {
                if i == 3 {
                    d.draw_line(x + 3, y + 5, x + 3, y + 22, t.line);

                    x += 8;
                }

                if button(&mut d, &font, t, label, x, y, mouse, click) {
                    match i {
                        0 => refresh = true,
                        1 => export = true,
                        2 => copy = true,
                        3 => paused = !paused,
                        4 => interval = (interval + 1) % 4,
                        _ => range = (range + 1) % 3,
                    }
                }

                x += width(&font, label, 16) + 16;
            }

            let mut right = w - margin;
            let y = y + if span < 1080 { 34 } else { 0 };

            for i in (0..3).rev() {
                let label = format!(
                    "{} {}{}",
                    ["CPU", "Battery", "SSD"][i],
                    thresholds[i],
                    if i == 0 { "C" } else { "%" }
                );

                let start = right - width(&font, &label, 15) - 55;

                text(&mut d, &font, &label, start, y + 5, 15, t.muted);

                for (delta, sign, px) in [(-1, "-", right - 50), (1, "+", right - 25)] {
                    if button(&mut d, &font, t, sign, px, y, mouse, click) {
                        thresholds[i] = (thresholds[i] + delta).clamp(bounds[i].0, bounds[i].1);

                        changed = true;
                    }
                }

                right = start - 12;
            }

            if !message.is_empty() {
                toast = std::mem::take(&mut message);
                shown = Instant::now();
            }

            let opacity = notice_alpha(shown.elapsed().as_secs_f32());

            if !toast.is_empty() && opacity > 0. {
                let label = fit(&font, &toast, span.min(460) - 32, 16);

                let tw = width(&font, &label, 16) + 32;
                let tx = w - margin - tw;

                let fade = |mut c: Color| {
                    c.a = (opacity * 255.) as u8;
                    c
                };

                d.draw_rectangle(tx, 101, tw, 38, fade(t.ink));

                text(&mut d, &font, &label, tx + 16, 111, 16, fade(t.bg));
            }

            if help {
                d.draw_rectangle(0, 0, w, h, Color::new(0, 0, 0, 140));

                let x = w / 2 - 260;
                let y = h / 2 - 233;

                d.draw_rectangle(x, y, 520, 466, t.bg);
                d.draw_rectangle_lines(x, y, 520, 466, t.line);

                text(
                    &mut d,
                    &font,
                    "Keyboard shortcuts",
                    x + 22,
                    y + 18,
                    22,
                    t.ink,
                );

                for (i, (keys, action)) in [
                    ("1 - 5", "Switch tabs"),
                    ("Tab / Shift+Tab", "Next / previous summary"),
                    ("F1 / F2 / F3", "Toggle CPU / GPU / SSD traces"),
                    ("Enter", "Open summary / return"),
                    ("J / K or arrows", "Scroll down / up"),
                    ("R / P", "Refresh / pause or resume"),
                    ("E / C", "Export / copy report"),
                    ("T / H", "Refresh interval / history range"),
                    ("U / B / S", "Raise CPU / battery / SSD limit"),
                    ("Shift + U / B / S", "Lower the corresponding limit"),
                    ("D", "Cycle color theme"),
                    ("? or /", "Toggle shortcuts"),
                    ("Q or Ctrl+Q", "Quit   |   Esc dismisses overlays"),
                ]
                .iter()
                .enumerate()
                {
                    let yy = y + 60 + i as i32 * 30;

                    text(&mut d, &font, keys, x + 22, yy, 16, t.ink);

                    text(&mut d, &font, action, x + 190, yy, 16, t.muted);
                }

                if pressed && !click {
                    help = false;
                }
            }
        }

        if cycle_theme {
            theme = (theme + 1) % 4;
            changed = true;
        }

        if next != section {
            section = next;
            scroll = 0;
            entry = 0.0;
        }

        if changed {
            if let Err(e) = save(
                &settings_path,
                &json!({
                    "theme": theme,
                    "dark": theme != 1,
                    "thresholds": thresholds
                }),
            ) {
                message = format!("Settings: {e}");
            }
        }

        if export || copy {
            let report = json!({
                "snapshot": current,
                "thresholds": thresholds,
                "history_samples": history.len()
            });

            if export {
                let path = root.join("report.json");

                message = match save(&path, &report) {
                    Ok(()) => {
                        format!("Saved {}", path.display())
                    }
                    Err(e) => format!("Export failed: {e}"),
                };
            }

            if copy {
                let s = serde_json::to_string_pretty(&report).unwrap_or_default();

                if let Ok(s) = std::ffi::CString::new(s) {
                    unsafe {
                        raylib::ffi::SetClipboardText(s.as_ptr());
                    }

                    message = "Report copied".into();
                }
            }
        }

        queued |= refresh;

        let full =
            queued || (!paused && last.elapsed() >= Duration::from_secs(intervals[interval]));

        if !pending && (full || (!paused && poll.elapsed() >= Duration::from_secs(2))) {
            pending = req.send(full).is_ok();
            poll = Instant::now();
            queued = false;
        }
    }
}
