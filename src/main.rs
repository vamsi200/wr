mod preferences;
use preferences::{BOUNDS, INTERVALS, Preferences, THEMES};
mod font_settings;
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
        let a = match index {
            1 => [
                0xfaf8f2, 0x282522, 0x615e57, 0xdcd8ce, 0x006f61, 0xb6370c, 0xb52c26,
            ],
            2 => [
                0x181818, 0xe4e4ef, 0xa6a6b1, 0x484848, 0x73c936, 0xffdd33, 0xf43841,
            ],
            3 => [
                0x2e3440, 0xeceff4, 0xb8c4d8, 0x4c566a, 0xa3be8c, 0xebcb8b, 0xbf616a,
            ],
            _ => [
                0x1b1b1b, 0xf7f2e8, 0xbdb8af, 0x393836, 0x7cd6bf, 0xff885d, 0xf28c85,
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
    Charge(f64, Option<f64>),
    Graph(Option<Vec<u64>>, Vec<f64>, Option<f64>),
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

fn items(s: &Value, h: &[Value], _samples: &[&Value], threshold: [i32; 3]) -> Vec<Item> {
    let mut out = vec![Item::Heading("NVMe storage".into())];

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
            out.push(Item::Bar(v, 0));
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

        out.push(Item::Group("Daily host writes"));
        let values = daily(h, d, snapshot_time(s));
        let peak = values
            .iter()
            .copied()
            .filter(|n| n.is_finite())
            .reduce(f64::max);
        if peak.is_some() {
            out.push(Item::Graph(None, values, peak))
        }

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

    out.push(Item::Heading("Battery".into()));

    if arr(&s["batteries"]).is_empty() {
        out.push(Item::Note("No battery detected".into()));
    }

    for b in arr(&s["batteries"]) {
        out.push(Item::Device(txt(&b["name"]).into()));

        let v = b["health"].as_f64();
        let l = level(v, threshold[1] as f64, true);

        out.push(row("Capacity retained", fmt(&b["health"], "%", 1), l));

        if let Some(v) = v {
            out.push(Item::Bar(v, 1));
        }

        out.push(val("Current charge", &b["charge"], "%", 0));

        if let Some(v) = b["charge"].as_f64() {
            out.push(Item::Charge(v, b["limit"].as_f64()));
        }

        out.push(row("Status", txt(&b["status"]), 0));
        out.push(val("Charge limit", &b["limit"], "%", 0));
        out.push(Item::Group("Wear history"));
        out.push(val("Charge cycles", &b["cycles"], "", 0));

        let (times, trend): (Vec<u64>, Vec<f64>) = h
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
                    .map(|v| (snapshot_time(sample), v))
            })
            .unzip();

        if trend.len() >= 2 {
            let peak = trend.iter().copied().reduce(f64::max);

            out.push(Item::Note("Capacity retained / last 30 days".into()));

            out.push(Item::Graph(
                Some(times.into_iter().rev().collect()),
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

    out.push(Item::Heading("Cooling & load".into()));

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

    out.push(Item::Heading("Current alerts".into()));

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

fn right(d: &mut impl RaylibDraw, f: &Font, s: &str, x: i32, y: i32, n: i32, c: Color) {
    text(d, f, s, x - width(f, s, n), y, n, c)
}
fn inside(m: Vector2, x: i32, y: i32, w: i32, h: i32) -> bool {
    m.x >= x as f32 && m.y >= y as f32 && m.x < (x + w) as f32 && m.y < (y + h) as f32
}
fn stripe(d: &mut impl RaylibDraw, t: Theme, x: i32, y: i32, w: i32, v: f64, c: Color) {
    for i in 0..50 {
        let a = x + i * w / 50;
        let b = x + (i + 1) * w / 50;
        d.draw_rectangle(a, y, b - a - 2, 16, t.line);
        let fill = ((b - a - 2) as f64 * (v / 2. - i as f64).clamp(0., 1.)).round() as i32;
        if fill > 0 {
            d.draw_rectangle(a, y, fill, 16, c)
        }
    }
}
fn tones(t: Theme) -> [Color; 3] {
    [
        t.warn,
        if t.bg.r > 150 {
            color(0x6340ac)
        } else {
            color(0xbaa7ff)
        },
        t.ok,
    ]
}

// One endpoint per rolling 24-hour bin. Never turn a missing day or counter reset into zero writes.
fn daily(history: &[Value], disk: &Value, end: u64) -> Vec<f64> {
    let mut points = [None; 31];
    for s in history.iter().rev() {
        let Some(age) = end.checked_sub(snapshot_time(s)) else {
            continue;
        };
        if age > 30 * 86400 {
            break;
        }
        let i = 30 - (age / 86400) as usize;
        if points[i].is_none() {
            points[i] = arr(&s["disks"])
                .iter()
                .find(|v| v["id"] == disk["id"])
                .and_then(|v| v["writes"].as_f64().map(|n| (n, age)));
        }
    }
    points[30] = disk["writes"].as_f64().map(|n| (n, 0));
    points
        .windows(2)
        .map(|p| match (p[0], p[1]) {
            (Some((a, old)), Some((b, new))) if b >= a && old - new >= 43200 => {
                (b - a) * 1000. * 86400. / (old - new) as f64
            }
            _ => f64::NAN,
        })
        .collect()
}
fn wrapped(f: &Font, s: &str, w: i32, n: i32) -> Vec<String> {
    let mut lines = vec![];
    let mut line = String::new();
    for word in s.split_whitespace() {
        let candidate = if line.is_empty() {
            word.to_owned()
        } else {
            format!("{line} {word}")
        };
        if width(f, &candidate, n) <= w {
            line = candidate;
            continue;
        }
        if !line.is_empty() {
            lines.push(std::mem::take(&mut line))
        }
        for c in word.chars() {
            if width(f, &format!("{line}{c}"), n) > w {
                lines.push(std::mem::take(&mut line))
            }
            line.push(c)
        }
    }
    lines.push(line);
    lines
}
fn hero(a: &str) -> bool {
    matches!(a, "Endurance used" | "Capacity retained" | "Current charge")
}
fn item_height(f: &Font, i: &Item, w: i32) -> i32 {
    match i {
        Item::Heading(_) => 48,
        Item::Device(s) => wrapped(f, s, w, 18).len() as i32 * 22 + 20,
        Item::Group(_) => 44,
        Item::Row(a, _, _) if hero(a) => 79,
        Item::Row(a, b, _) => {
            if width(f, a, 17) + width(f, b, 17) + 18 > w {
                (wrapped(f, a, w, 17).len() + wrapped(f, b, w, 17).len()) as i32 * 21 + 14
            } else {
                39
            }
        }
        Item::Graph(..) => 165,
        Item::Bar(..) | Item::Charge(..) => 42,
        Item::Note(s) => wrapped(f, s, w, 16).len() as i32 * 21 + 12,
    }
}
fn draw_item(
    d: &mut impl RaylibDraw,
    f: &Font,
    t: Theme,
    i: &Item,
    x: i32,
    y: i32,
    w: i32,
    meter: f32,
) {
    match i {
        Item::Heading(s) => text(d, f, s, x, y + 9, 26, t.ink),
        Item::Device(s) | Item::Note(s) => {
            let device = matches!(i, Item::Device(_));
            let n = if device { 18 } else { 16 };
            if device {
                d.draw_line(x, y, x + w, y, t.line)
            }
            for (j, line) in wrapped(f, s, w, n).iter().enumerate() {
                text(d, f, line, x, y + 8 + j as i32 * 22, n, t.muted)
            }
        }
        Item::Group(s) => text(d, f, &s.to_uppercase(), x, y + 18, 15, t.muted),
        Item::Row(a, b, l) if hero(a) => {
            text(d, f, &a.to_uppercase(), x, y + 8, 15, t.muted);
            text(d, f, b, x, y + 30, 42, if *l >= 2 { t.warn } else { t.ink });
        }
        Item::Row(a, b, l) => {
            d.draw_line(x, y, x + w, y, t.line);
            if width(f, a, 17) + width(f, b, 17) + 18 > w {
                let mut yy = y + 6;
                for line in wrapped(f, a, w, 17) {
                    text(d, f, &line, x, yy, 17, t.muted);
                    yy += 21
                }
                for line in wrapped(f, b, w, 17) {
                    text(d, f, &line, x, yy, 17, shade(t, *l));
                    yy += 21
                }
            } else {
                text(d, f, a, x, y + 10, 17, t.ink);
                right(d, f, b, x + w, y + 10, 17, shade(t, *l))
            }
        }
        Item::Charge(v, limit) => {
            d.draw_rectangle_lines(x, y, w - 7, 30, t.muted);
            d.draw_rectangle(x + w - 6, y + 9, 5, 12, t.muted);
            let fill = ((w - 17) as f64 * v.clamp(0., 100.) / 100. * meter as f64) as i32;
            if fill > 0 {
                d.draw_rectangle(x + 5, y + 5, fill, 20, t.ok)
            }
            if let Some(l) = limit {
                d.draw_rectangle(
                    x + 5 + ((w - 17) as f64 * l.clamp(0., 100.) / 100.) as i32,
                    y + 2,
                    2,
                    26,
                    t.ink,
                )
            }
        }
        Item::Bar(v, k) => stripe(
            d,
            t,
            x,
            y + 6,
            w,
            *v * meter as f64,
            if *k == 0 { t.warn } else { t.ok },
        ),
        Item::Graph(times, v, peak) => {
            let Some(high) = *peak else { return };
            let bars = times.is_none();
            let low = if bars {
                0.
            } else {
                v.iter().copied().reduce(f64::min).unwrap_or(0.)
            };
            let base = y + 132;
            for j in 0..4 {
                d.draw_line(x, base - j * 33, x + w, base - j * 33, t.line)
            }
            let caption = if bars {
                format!("Peak {high:.1} GB/day")
            } else {
                format!("{low:.2}% - {high:.2}%")
            };
            text(d, f, &caption, x, y + 4, 15, t.muted);
            let mut prev = None;
            for (j, value) in v.iter().enumerate() {
                if !value.is_finite() {
                    continue;
                }
                let a = x + j as i32 * w / v.len() as i32;
                let height = if high == low && !bars {
                    50
                } else {
                    ((value - low) / (high - low).max(1e-9) * 99.) as i32
                };
                if bars {
                    d.draw_rectangle(a, base - height.max(1), w / 30 - 2, height.max(1), t.warn)
                } else {
                    let times = times.as_ref().unwrap();
                    let duration = times.last().unwrap().saturating_sub(times[0]).max(1);
                    let px = x
                        + (times[j].saturating_sub(times[0]) as f64 / duration as f64 * w as f64)
                            .round() as i32;
                    if prev == Some((px, base - height)) {
                        continue;
                    }
                    if let Some((ox, oy)) = prev {
                        if px > ox {
                            d.draw_rectangle(ox, oy, px - ox, base - oy, Color { a: 24, ..t.ok });
                            d.draw_rectangle(ox, oy, px - ox, 2, t.ok);
                        }
                        d.draw_line(px, oy, px, base - height, t.ok)
                    }
                    prev = Some((px, base - height));
                }
            }
            text(
                d,
                f,
                if bars { "30 days ago" } else { "Oldest sample" },
                x,
                base + 8,
                15,
                t.muted,
            );
            right(d, f, "Latest", x + w, base + 8, 15, t.muted);
        }
    }
}
const KINDS: [&str; 3] = ["CPU", "GPU", "NVMe"];
const PERIODS: [&str; 4] = ["Live", "1h", "24h", "7d"];
fn traces(
    d: &mut impl RaylibDraw,
    f: &Font,
    t: Theme,
    o: &Overview,
    current: &Value,
    x: i32,
    y: i32,
    w: i32,
    rh: i32,
    m: Vector2,
    click: bool,
    show: &mut [bool; 3],
    focus: usize,
    next: &mut usize,
    range: &mut usize,
) {
    text(d, f, "Temperature", x, y + 16, 26, t.ink);
    for (i, name) in PERIODS.iter().enumerate() {
        let px = x + w - 201 + i as i32 * 52;
        if button(d, f, t, name, px, y + 14, m, click) {
            *range = i
        }
        if *range == i {
            d.draw_rectangle(px + 8, y + 42, width(f, name, 16), 2, t.warn)
        }
    }
    let start = y + 58;
    let left = x + w * 18 / 100;
    let len = w - w * 18 / 100 - 105;
    let window = o.window().max(1);
    let over_plot = inside(m, left, start, len, 3 * rh);
    let when = o
        .end
        .saturating_sub((((left + len) as f32 - m.x) / len as f32 * window as f32).max(0.) as u64);
    let hover = over_plot
        && o.traces
            .iter()
            .enumerate()
            .any(|(i, p)| show[i] && p.iter().any(|p| p.0.abs_diff(when) <= window / 30 + 3));
    if hover {
        text(
            d,
            f,
            &time_label(o.end - when),
            x + 183,
            y + 21,
            16,
            t.muted,
        )
    }
    let mut low = 25f64;
    let mut high = 85f64;
    for &(_, v) in o.traces.iter().flatten() {
        low = low.min(v - 2.);
        high = high.max(v + 2.)
    }
    for (i, data) in o.traces.iter().enumerate() {
        let yy = start + i as i32 * rh;
        let mid = yy + rh / 2;
        let c = tones(t)[i];
        d.draw_line(x, yy, x + w, yy, t.line);
        if click && inside(m, x, yy, left - x, rh / 2) {
            show[i] = !show[i]
        }
        if click && inside(m, x, mid, left - x, rh / 2) {
            *next = 3
        }
        if i < 2 && focus == i + 2 {
            d.draw_rectangle(x - 10, yy + 8, 3, rh - 16, c)
        }
        if show[i] {
            d.draw_circle(x + 5, mid - 16, 4., c)
        } else {
            d.draw_circle_lines(x + 5, mid - 16, 4., t.muted)
        }
        text(
            d,
            f,
            KINDS[i],
            x + 18,
            mid - 25,
            17,
            if show[i] { c } else { t.muted },
        );
        let nearest = if hover {
            data.iter()
                .min_by_key(|p| p.0.abs_diff(when))
                .filter(|p| p.0.abs_diff(when) <= window / 30 + 3)
        } else {
            None
        };
        let value = if hover && show[i] {
            nearest.map(|p| p.1)
        } else {
            temp(current, KINDS[i])
        };
        if let Some(v) = value {
            let label = format!("{v:.0}");
            text(d, f, &label, x, mid - 3, 32, t.ink);
            let dx = x + width(f, &label, 32) + 5;
            d.draw_circle_lines(dx, mid + 6, 2.8, t.ink);
            text(d, f, "C", dx + 5, mid + 1, 19, t.ink);
        } else {
            text(d, f, "n/a", x, mid, 22, t.muted)
        }
        for j in 0..=6 {
            for k in (6..rh - 4).step_by(5) {
                d.draw_rectangle(left + j * len / 6, yy + k, 1, 2, t.line)
            }
        }
        if !show[i] || data.is_empty() {
            text(
                d,
                f,
                if !show[i] {
                    "Hidden  /  click sensor to show"
                } else {
                    "No sensor samples"
                },
                left + 12,
                mid - 9,
                16,
                t.muted,
            );
            continue;
        }
        let (mut min, mut max, mut sum) = (f64::INFINITY, f64::NEG_INFINITY, 0.);
        let point = |(time, v): (u64, f64)| {
            let px =
                left + len - ((o.end - time) as f64 / window as f64 * len as f64).round() as i32;
            let py = yy + rh - 8 - ((v - low) / (high - low) * (rh - 16) as f64) as i32;
            (px, py)
        };
        let mut prev = None;
        let mut last_stamp = None;
        for &(stamp, v) in data {
            min = min.min(v);
            max = max.max(v);
            sum += v;
            let (px, py) = point((stamp, v));
            if last_stamp.is_some_and(|old| stamp - old > if o.range == 120 { 10 } else { 610 }) {
                prev = None
            }
            last_stamp = Some(stamp);
            if let Some((ox, oy)) = prev {
                for j in ox..px {
                    let sy = oy + (py - oy) * (j - ox) / (px - ox);
                    d.draw_rectangle_gradient_v(
                        j,
                        sy,
                        1,
                        yy + rh - sy,
                        Color { a: 58, ..c },
                        Color { a: 1, ..c },
                    );
                }
                d.draw_line_ex(
                    Vector2::new(ox as f32, oy as f32),
                    Vector2::new(px as f32, py as f32),
                    1.9,
                    c,
                )
            }
            prev = Some((px, py))
        }
        if hover {
            d.draw_line(m.x as i32, yy, m.x as i32, yy + rh, c)
        }
        if let Some(&(px, py)) = if hover { nearest } else { data.last() } {
            let (a, b) = point((px, py));
            d.draw_circle(a, b, 3.6, c)
        }
        for (j, (name, v)) in [("avg", sum / data.len() as f64), ("max", max), ("min", min)]
            .iter()
            .enumerate()
        {
            let by = mid - 30 + j as i32 * 21;
            text(d, f, name, x + w - 82, by, 15, t.muted);
            right(d, f, &format!("{v:.1}"), x + w, by, 16, t.ink)
        }
    }
    let base = start + rh * 3;
    d.draw_line(left, base, left + len, base, t.line);
    for j in 0..=3 {
        let label = time_label(window * (3 - j) / 3);
        text(
            d,
            f,
            &label,
            left + len * j as i32 / 3 - width(f, &label, 15) / 2,
            base + 9,
            15,
            t.muted,
        );
    }
}
fn limits_ui(
    d: &mut impl RaylibDraw,
    f: &Font,
    t: Theme,
    o: &Overview,
    s: &Value,
    x: i32,
    y: i32,
    w: i32,
    m: Vector2,
    click: bool,
    held: bool,
    drag: &mut Option<usize>,
    limits: &mut [i32; 3],
    bounds: &[(i32, i32); 3],
) -> bool {
    let mut changed = false;
    text(d, f, "Alert thresholds", x, y + 15, 26, t.ink);
    for (i, key) in [Some(0), None, None, Some(2), Some(1)]
        .into_iter()
        .enumerate()
    {
        let yy = y + 62 + i as i32 * 69;
        let unit = if i < 3 { " C" } else { "%" };
        let name = ["CPU", "GPU", "NVMe", "SSD wear", "Battery health"][i];
        let value = if i < 3 {
            temp(s, name)
        } else {
            o.cards[i - 3].3
        };
        d.draw_line(x, yy, x + w, yy, t.line);
        text(d, f, name, x, yy + 10, 18, t.ink);
        text(
            d,
            f,
            &value.map_or("Unavailable".into(), |v| format!("Now {v:.1}{unit}")),
            x,
            yy + 34,
            15,
            t.muted,
        );
        let a = x + 155;
        let len = w - 348;
        let by = yy + 32;
        d.draw_rectangle(a, by, len, 4, t.line);
        let limit = if let Some(k) = key {
            let (lo, hi) = bounds[k];
            if click && inside(m, a - 5, by - 14, len + 10, 30) {
                *drag = Some(k)
            }
            let old = limits[k];
            if *drag == Some(k) && (held || click) {
                limits[k] = lo
                    + (((m.x - a as f32) / len as f32).clamp(0., 1.) * (hi - lo) as f32).round()
                        as i32
            }
            for (sign, delta, dx) in [("-", -1, -60), ("+", 1, -30)] {
                if button(d, f, t, sign, x + w + dx, yy + 19, m, click) {
                    limits[k] = (limits[k] + delta).clamp(lo, hi)
                }
            }
            changed |= old != limits[k];
            let p = (limits[k] - lo).clamp(0, hi - lo) * len / (hi - lo);
            d.draw_rectangle(a, by, p, 4, t.warn);
            d.draw_circle(a + p, by + 2, 7., t.warn);
            limits[k]
        } else {
            let v = if i == 1 { 85 } else { 70 };
            if let Some(n) = value {
                d.draw_rectangle(
                    a,
                    by,
                    (len as f64 * n.clamp(0., 100.) / 100.) as i32,
                    4,
                    tones(t)[i],
                )
            }
            d.draw_rectangle(a + len * v / 100, by - 5, 2, 14, t.ink);
            right(d, f, "Fixed", x + w, yy + 24, 15, t.muted);
            v
        };
        let prefix = if i == 4 { "Below" } else { "At least" };
        let l = level(value, limit as f64, i == 4);
        right(
            d,
            f,
            &format!("{prefix} {limit}{unit}"),
            x + w - 69,
            yy + 24,
            16,
            if l == 2 { t.warn } else { t.ink },
        )
    }
    changed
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
fn detail_layout<'a>(
    f: &Font,
    items: &'a [Item],
    section: usize,
    w: i32,
) -> (Vec<Placement<'a>>, i32) {
    let mut rows = vec![];
    let split = w >= 720 && section != 4;
    let gap = 56;
    let first = if split {
        (w - gap) * if section == 1 { 52 } else { 50 } / 100
    } else {
        w
    };
    let mut y = [0; 2];
    let mut lane = 0;
    for it in items {
        if matches!(it, Item::Device(_)) || matches!(it,Item::Heading(_) if section!=0) {
            let top = y[0].max(y[1]) + 6;
            rows.push((it, 0, top, w));
            y = [top + item_height(f, it, w); 2];
            lane = 0;
            continue;
        }
        if split {
            match it {
                Item::Row(a, _, _) if a == "Current charge" => lane = 1,
                Item::Group("Health" | "Charging" | "Cooling & throttling") => lane = 1,
                Item::Group("Daily host writes" | "Wear history" | "NVIDIA") => lane = 0,
                Item::Heading(s) if s == "BATTERY" || s == "STORAGE" => lane = 1,
                _ => {}
            }
        }
        let (x, len) = if lane == 0 {
            (0, first)
        } else {
            (first + gap, w - first - gap)
        };
        rows.push((it, x, y[lane], len));
        y[lane] += item_height(f, it, len)
    }
    (rows, y[0].max(y[1]) + 18)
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

fn zoom_limit(w: i32, h: i32) -> i32 {
    (w / 64).min(h / 42).clamp(10, 20) * 10
}

fn main() {
    let root = data_dir();
    let history_path = root.join("history.json");
    let mut prefs = Preferences::legacy(&load(&root.join("settings.json")));
    let themes = THEMES;
    let intervals = INTERVALS;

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

    let (mut fonts, mut font) = font_settings::Fonts::new(&mut rl, &th, &mut prefs);
    let wordmark = font_settings::wordmark(&mut rl, &th);
    let mut settings = false;
    let mut drag = None;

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

    let ranges = [120, 3600, 86400, 604800];

    let mut range = 0usize;
    let mut scroll = 0i32;
    let mut message = fonts.notice.clone();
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

        if let Some(status) = fonts.update(&mut rl, &th, &mut font, &mut prefs) {
            message = status;
        }
        let Preferences {
            mut theme,
            mut zoom_pct,
            mut interval,
            mut thresholds,
        } = prefs;
        let logo = wordmark.as_ref().unwrap_or(&font);
        let key = |k| rl.is_key_pressed(k);

        if key(KEY_Q) {
            break;
        }

        if key(KEY_ESCAPE) {
            settings = false;
            help = false;
            toast.clear();
        }

        if !settings && key(KEY_SLASH) {
            help = !help;
        }

        let shift = rl.is_key_down(KEY_LEFT_SHIFT) || rl.is_key_down(KEY_RIGHT_SHIFT);

        let mut refresh = !help && !settings && key(KEY_R);
        let mut export = !help && !settings && key(KEY_E);
        let mut copy = !help && !settings && key(KEY_C);
        let mut changed = false;
        let mut next = section;

        let mut cycle_theme = false;

        let bounds = BOUNDS;

        if !help && !settings {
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

            if section == 0 || section == 3 {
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
                range = (range + 1) % 4;
            }

            for (i, k) in [KEY_U, KEY_B, KEY_S].iter().enumerate() {
                if key(*k) {
                    thresholds[i] = (thresholds[i] + if shift { -1 } else { 1 })
                        .clamp(bounds[i].0, bounds[i].1);

                    message = format!(
                        "{} limit {}{}",
                        ["CPU", "Battery", "SSD"][i],
                        thresholds[i],
                        if i == 0 { " C" } else { "%" }
                    );
                    changed = true;
                }
            }
        }

        let sw = rl.get_screen_width();
        let sh = rl.get_screen_height();
        let limit = zoom_limit(sw, sh);
        let ctrl = rl.is_key_down(KEY_LEFT_CONTROL) || rl.is_key_down(KEY_RIGHT_CONTROL);

        if ctrl {
            let effective = zoom_pct.min(limit);
            let requested = if key(KEY_ZERO) || key(KEY_KP_0) {
                Some(100)
            } else if key(KEY_EQUAL) || key(KEY_KP_ADD) {
                Some(effective + 10)
            } else if key(KEY_MINUS) || key(KEY_KP_SUBTRACT) {
                Some(effective - 10)
            } else {
                None
            };
            if let Some(target) = requested {
                if target <= limit {
                    zoom_pct = target.max(70);
                    changed = true;
                }
                drag = None;
                message = if target > limit {
                    format!("Zoom {limit}% - enlarge window to zoom further")
                } else {
                    format!("Zoom {zoom_pct}%")
                };
            }
        }

        let scale = zoom_pct.min(limit) as f32 / 100.;
        let w = (sw as f32 / scale).round() as i32;
        let h = (sh as f32 / scale).round() as i32;
        let physical = |v: i32| (v as f32 * scale).round() as i32;
        let dt = rl.get_frame_time().min(0.05);
        let mouse = rl.get_mouse_position() / scale;

        let pressed = rl.is_mouse_button_pressed(MouseButton::MOUSE_BUTTON_LEFT);

        let click = pressed && !help && !settings;
        let t = Theme::new(theme);
        let margin = (w / 25).max((w - 1440) / 2);
        let span = w - 2 * margin;
        let nav = ["Overview", "Storage", "Battery", "Thermals", "Alerts"];
        let actions = [
            "Keys [?]",
            themes[theme],
            if paused { "Resume" } else { "Pause" },
            "Settings",
        ];
        let needed = nav.iter().map(|s| width(&font, s, 16) + 23).sum::<i32>()
            + actions
                .iter()
                .map(|s| width(&font, s, 16) + 21)
                .sum::<i32>()
            + width(logo, "w&r", 36)
            + 32;
        let narrow = span < needed.max(800);
        let top = if narrow { 92 } else { 69 };
        let bottom = h - 48;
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

        let rh = ((bottom - top - 246) / 3).clamp(86, 136);
        if section == 0 && key(KEY_TAB) && focus < 2 {
            scroll = (58 + 3 * rh + 47 + 130 - (bottom - top)).max(0)
        }

        let chart = 58 + rh * 3 + 47;
        let prefix = match section {
            0 => chart + 144,
            3 => chart + 118,
            4 => 425,
            _ => 0,
        };

        let details = if section == 0 {
            &overview.side
        } else {
            &groups[section - 1]
        };

        let (rows, size) = detail_layout(&font, details, section, span);
        let total = prefix + size;
        let held = rl.is_mouse_button_down(MouseButton::MOUSE_BUTTON_LEFT) && !help && !settings;
        if section != 4 || !held {
            drag = None
        }

        let max_scroll = (total - (bottom - top)).max(0);

        if !help && !settings {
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
            let mut frame = rl.begin_drawing(&th);
            let mut d = frame.begin_mode2D(Camera2D {
                zoom: scale,
                ..Default::default()
            });

            d.clear_background(t.bg);

            let mut x = margin;
            for (c, ink) in [("w", t.ink), ("&", t.warn), ("r", t.ink)] {
                text(&mut d, logo, c, x, 13, 36, ink);
                x += width(logo, c, 36) - 3;
            }

            x = if narrow { margin } else { x + 27 };
            let nav_y = if narrow { 53 } else { 19 };

            for (i, name) in nav.iter().enumerate() {
                let tw = width(&font, name, 16);
                if button(
                    &mut d,
                    &font,
                    Theme {
                        ink: if i == section { t.ink } else { t.muted },
                        ..t
                    },
                    name,
                    x,
                    nav_y,
                    mouse,
                    click,
                ) {
                    next = i
                }
                if section == i {
                    d.draw_rectangle(x + 8, nav_y + 29, tw, 2, t.warn)
                }
                x += tw + 23
            }

            let mut end = w - margin;

            for (i, name) in actions.iter().enumerate() {
                end -= width(&font, name, 16) + 21;
                if button(&mut d, &font, t, name, end, 19, mouse, click) {
                    match i {
                        0 => help = true,
                        1 => cycle_theme = true,
                        3 => settings = true,
                        _ => paused = !paused,
                    }
                }
            }

            d.draw_line(margin, top - 1, w - margin, top - 1, t.line);
            {
                let mut d = d.begin_scissor_mode(
                    physical(margin - 12),
                    physical(top),
                    physical(w - margin + 12) - physical(margin - 12),
                    physical(bottom) - physical(top),
                );

                let m = if !help && !settings && inside(mouse, 0, top, w, bottom - top) {
                    mouse
                } else {
                    Vector2::new(-9999., -9999.)
                };

                let click = click && m.x >= 0.;

                if matches!(section, 0 | 3) {
                    traces(
                        &mut d,
                        &font,
                        t,
                        &overview,
                        &current,
                        margin,
                        offset,
                        span,
                        rh,
                        m,
                        click,
                        &mut show,
                        if section == 0 { focus } else { usize::MAX },
                        &mut next,
                        &mut range,
                    );

                    let y = offset + chart;
                    d.draw_line(margin, y, w - margin, y, t.line);

                    if section == 0 {
                        d.draw_line(w / 2, y + 19, w / 2, y + 110, t.line);

                        for i in 0..2 {
                            let x = margin + i as i32 * (span / 2 + 26);
                            let len = span / 2 - 26;
                            let (value, desc, l, v) = &overview.cards[i];
                            let over = inside(m, x, y, len, 124);

                            if over && click {
                                next = i + 1
                            }

                            let c = if i == 0 { t.warn } else { t.ok };

                            if focus == i || over {
                                d.draw_rectangle(x, y, len, 2, c)
                            }

                            let title = ["SSD wear", "Battery health"][i];
                            text(&mut d, &font, title, x, y + 29, 20, t.ink);

                            let a = x + width(&font, title, 20) + 13;
                            d.draw_line(a, y + 42, a + 9, y + 33, c);
                            d.draw_line(a + 3, y + 33, a + 9, y + 33, c);
                            d.draw_line(a + 9, y + 33, a + 9, y + 39, c);

                            right(
                                &mut d,
                                &font,
                                value,
                                x + len,
                                y + 19,
                                32,
                                if *l == 2 { t.bad } else { t.ink },
                            );

                            stripe(
                                &mut d,
                                t,
                                x,
                                y + 62,
                                len,
                                if v.is_some() {
                                    animated[i] as f64 * ease(meter) as f64
                                } else {
                                    0.
                                },
                                c,
                            );

                            let extra = if i == 1 {
                                overview
                                    .side
                                    .iter()
                                    .find_map(|it| match it {
                                        Item::Row(k, v, _) if k == "Cycles" && v != "n/a" => {
                                            Some(format!("{v} cycles"))
                                        }
                                        _ => None,
                                    })
                                    .unwrap_or_default()
                            } else if desc.contains("written") {
                                desc.clone()
                            } else {
                                String::new()
                            };

                            text(
                                &mut d,
                                &font,
                                ["Endurance used", "Capacity retained"][i],
                                x,
                                y + 90,
                                15,
                                t.muted,
                            );

                            right(&mut d, &font, &extra, x + len, y + 90, 15, t.muted)
                        }

                        d.draw_line(margin, y + 128, w - margin, y + 128, t.line)
                    } else {
                        for i in 0..3 {
                            let x = margin + i as i32 * span / 3;
                            let len = span / 3 - 29;
                            let limit = [thresholds[0], 85, 70][i];
                            let v = temp(&current, KINDS[i]);

                            text(
                                &mut d,
                                &font,
                                &format!("{} HEADROOM", KINDS[i]),
                                x,
                                y + 15,
                                15,
                                t.muted,
                            );

                            text(
                                &mut d,
                                &font,
                                &v.map_or("n/a".into(), |n| format!("{:.0} C", limit as f64 - n)),
                                x,
                                y + 37,
                                26,
                                t.ink,
                            );

                            d.draw_rectangle(x, y + 72, len, 4, t.line);

                            if let Some(v) = v {
                                d.draw_rectangle(
                                    x,
                                    y + 72,
                                    (v.clamp(0., 100.) * len as f64 / 100.) as i32,
                                    4,
                                    tones(t)[i],
                                )
                            }

                            d.draw_rectangle(x + limit * len / 100, y + 68, 2, 12, t.ink);
                            text(
                                &mut d,
                                &font,
                                &format!("Limit {limit} C"),
                                x,
                                y + 86,
                                15,
                                t.muted,
                            )
                        }
                    }
                } else if section == 4 {
                    changed |= limits_ui(
                        &mut d,
                        &font,
                        t,
                        &overview,
                        &current,
                        margin,
                        offset,
                        span,
                        if drag.is_some() { mouse } else { m },
                        click,
                        held,
                        &mut drag,
                        &mut thresholds,
                        &bounds,
                    )
                }

                for (it, dx, dy, len) in rows {
                    let y = offset + prefix + dy;
                    if y < bottom && y + item_height(&font, it, len) > top {
                        draw_item(&mut d, &font, t, it, margin + dx, y, len, ease(meter))
                    }
                }
            }

            if max_scroll > 0 {
                let sh = bottom - top;
                let thumb = (sh * sh / total).max(20);
                d.draw_rectangle(
                    w - margin + 11,
                    top + ((sh - thumb) as i64 * scroll as i64 / max_scroll as i64) as i32,
                    3,
                    thumb,
                    t.muted,
                )
            }

            d.draw_line(margin, bottom, w - margin, bottom, t.line);
            let status = if paused {
                "Paused".into()
            } else if current.is_null() {
                "Collecting...".into()
            } else {
                format!("Sensors {}s ago", received.elapsed().as_secs())
            };

            let issues = groups[3]
                .iter()
                .filter(|v| matches!(v,Item::Group(g) if *g!="Monitoring"))
                .count();

            text(&mut d, &font, &status, margin, bottom + 16, 15, t.muted);

            let mut x = margin + 130;
            for (i, name) in [
                "Refresh",
                "Export",
                "Copy",
                &format!("Every {}s", intervals[interval]),
                PERIODS[range],
            ]
            .iter()
            .enumerate()
            {
                if button(&mut d, &font, t, name, x, bottom + 10, mouse, click) {
                    match i {
                        0 => refresh = true,
                        1 => export = true,
                        2 => copy = true,
                        3 => interval = (interval + 1) % 4,
                        _ => range = (range + 1) % 4,
                    }
                }
                x += width(&font, name, 16) + 21
            }

            let status = if issues > 0 {
                format!("{issues} alert{}", if issues == 1 { "" } else { "s" })
            } else if current.is_null() {
                "Waiting".into()
            } else if narrow {
                "No alerts".into()
            } else {
                "No active alerts".into()
            };

            if button(
                &mut d,
                &font,
                Theme {
                    ink: if issues > 0 { t.warn } else { t.muted },
                    ..t
                },
                &status,
                w - margin - width(&font, &status, 16) - 16,
                bottom + 10,
                mouse,
                click,
            ) {
                next = 4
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

            if settings {
                d.draw_rectangle(0, 0, w, h, Color::new(0, 0, 0, 150));
                let x = (w - 560) / 2;
                let y = (h - 254) / 2;
                let px = x + 24;

                d.draw_rectangle(x, y, 560, 254, t.bg);
                d.draw_rectangle_lines(x, y, 560, 254, t.line);

                text(&mut d, &font, "Settings", px, y + 17, 24, t.ink);
                d.draw_line(px, y + 56, x + 536, y + 56, t.line);

                text(&mut d, &font, "Interface font", px, y + 73, 19, t.ink);
                let file = fonts.active.to_string_lossy();

                text(
                    &mut d,
                    &font,
                    &fit(&font, &file, 510, 16),
                    px,
                    y + 102,
                    16,
                    t.muted,
                );

                let select = pressed && !click;

                if button(
                    &mut d,
                    &font,
                    Theme { ink: t.warn, ..t },
                    "Choose font...",
                    px - 8,
                    y + 136,
                    mouse,
                    select,
                ) {
                    fonts.choose();
                }

                if button(
                    &mut d,
                    &font,
                    t,
                    "Use system font",
                    px + 192,
                    y + 136,
                    mouse,
                    select,
                ) {
                    fonts.reset();
                }

                text(
                    &mut d,
                    &font,
                    "~/.config/wr/config.toml",
                    px,
                    y + 181,
                    15,
                    t.muted,
                );

                text(
                    &mut d,
                    &font,
                    &fit(&font, &fonts.notice, 510, 15),
                    px,
                    y + 213,
                    15,
                    t.ink,
                );

                if button(&mut d, &font, t, "Close", x + 457, y + 16, mouse, select)
                    || (select && !inside(mouse, x, y, 560, 254))
                {
                    settings = false;
                }
            }

            if help {
                d.draw_rectangle(0, 0, w, h, Color::new(0, 0, 0, 140));

                let x = w / 2 - 260;
                let row_height = ((h - 80) / 14).min(30);
                let panel = 64 + 14 * row_height;
                let y = (h - panel) / 2;

                d.draw_rectangle(x, y, 520, panel, t.bg);
                d.draw_rectangle_lines(x, y, 520, panel, t.line);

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
                    ("R / P or Space", "Refresh / pause or resume"),
                    ("E / C", "Export / copy report"),
                    ("T / H", "Refresh interval / history range"),
                    ("U / B / S", "Raise CPU / battery / SSD limit"),
                    ("Shift + U / B / S", "Lower the corresponding limit"),
                    ("D", "Cycle color theme"),
                    ("Ctrl + / - / 0", "Zoom in / out / reset to 100%"),
                    ("? or /", "Toggle shortcuts"),
                    ("Q or Ctrl+Q", "Quit   |   Esc dismisses overlays"),
                ]
                .iter()
                .enumerate()
                {
                    let yy = y + 55 + i as i32 * row_height;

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

        if changed || interval != prefs.interval {
            let updated = Preferences {
                theme,
                zoom_pct,
                interval,
                thresholds,
            };
            if let Err(e) = fonts.save_preferences(prefs, updated) {
                message = format!("Settings: {e}");
            }
            prefs = updated;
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
