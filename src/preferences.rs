use serde_json::Value;
use toml_edit::{DocumentMut, Item, Table, value};

pub const THEMES: [&str; 4] = ["Dark", "Light", "Gruber Darker", "Nord"];
pub const INTERVALS: [u64; 4] = [10, 30, 60, 300];
pub const BOUNDS: [(i32, i32); 3] = [(60, 100), (50, 95), (50, 100)];
const KEYS: [&str; 3] = ["cpu_celsius", "battery_health_percent", "ssd_wear_percent"];

#[derive(Clone, Copy, PartialEq)]
pub struct Preferences {
    pub theme: usize,
    pub zoom_pct: i32,
    pub interval: usize,
    pub thresholds: [i32; 3],
}

impl Preferences {
    pub fn legacy(cfg: &Value) -> Self {
        let mut thresholds = [85, 80, 80];
        for (i, (lo, hi)) in BOUNDS.into_iter().enumerate() {
            if let Some(n) = cfg["thresholds"][i].as_i64() {
                thresholds[i] = n.clamp(lo as i64, hi as i64) as i32;
            }
        }

        Self {
            theme: cfg["theme"]
                .as_u64()
                .filter(|n| *n < 4)
                .map(|n| n as usize)
                .unwrap_or_else(|| usize::from(!cfg["dark"].as_bool().unwrap_or(true))),
            zoom_pct: cfg["zoom_pct"].as_i64().unwrap_or(100).clamp(70, 200) as i32 / 10 * 10,
            interval: 1,
            thresholds,
        }
    }

    pub fn read(mut self, doc: &DocumentMut) -> Result<Self, String> {
        for section in ["ui", "monitor", "alerts"] {
            if doc.get(section).is_some_and(|item| !item.is_table_like()) {
                return Err(format!("Expected [{section}] in config.toml"));
            }
        }

        let get = |section: &str, key: &str| doc.get(section).and_then(|s| s.get(key));

        if let Some(item) = get("ui", "theme") {
            let name = item.as_str().ok_or("Expected a theme name")?;
            self.theme = THEMES
                .iter()
                .position(|s| s.eq_ignore_ascii_case(name))
                .ok_or("Unknown theme")?;
        }

        if let Some(item) = get("ui", "zoom_pct") {
            let n = item
                .as_integer()
                .filter(|n| (70..=200).contains(n) && *n % 10 == 0)
                .ok_or("Zoom must be 70 to 200 in steps of 10")?;
            self.zoom_pct = n as i32;
        }

        if let Some(item) = get("monitor", "refresh_seconds") {
            self.interval = INTERVALS
                .iter()
                .position(|n| Some(*n as i64) == item.as_integer())
                .ok_or("Refresh must be 10, 30, 60 or 300 seconds")?;
        }

        for (i, k) in KEYS.iter().enumerate() {
            let (lo, hi) = BOUNDS[i];
            if let Some(item) = get("alerts", k) {
                self.thresholds[i] = item
                    .as_integer()
                    .filter(|n| (lo as i64..=hi as i64).contains(n))
                    .ok_or_else(|| format!("{k} must be between {lo} and {hi}"))?
                    as i32;
            }
        }

        Ok(self)
    }

    // Fill missing keys and change only preferences edited in this frame.
    pub fn merge(self, doc: &mut DocumentMut, old: Self) -> Result<(), String> {
        let mut set = |section: &str, key: &str, item: Item, changed: bool| -> Result<(), String> {
            if !doc.contains_key(section) {
                doc[section] = Item::Table(Table::new());
            }

            let table = doc[section]
                .as_table_like_mut()
                .ok_or_else(|| format!("Expected [{section}]"))?;

            if changed || !table.contains_key(key) {
                table.insert(key, item);
            }

            Ok(())
        };

        set(
            "ui",
            "theme",
            value(THEMES[self.theme]),
            self.theme != old.theme,
        )?;

        set(
            "ui",
            "zoom_pct",
            value(self.zoom_pct as i64),
            self.zoom_pct != old.zoom_pct,
        )?;

        set(
            "monitor",
            "refresh_seconds",
            value(INTERVALS[self.interval] as i64),
            self.interval != old.interval,
        )?;

        for (i, k) in KEYS.iter().enumerate() {
            set(
                "alerts",
                k,
                value(self.thresholds[i] as i64),
                self.thresholds[i] != old.thresholds[i],
            )?;
        }

        Ok(())
    }
}
