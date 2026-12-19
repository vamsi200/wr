use crate::preferences::Preferences;
use raylib::prelude::*;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
use toml_edit::{DocumentMut, Item, Table, value};

type Selection = Result<Option<String>, String>;

pub struct Fonts {
    config: PathBuf,
    previous: Result<String, String>,
    poll: Instant,
    picker: Option<mpsc::Receiver<Selection>>,
    reset: bool,
    pub active: PathBuf,
    pub notice: String,
}

fn read_config(file: &Path) -> Result<String, String> {
    match fs::read_to_string(file) {
        Ok(s) => Ok(s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(format!("Cannot read config.toml: {e}")),
    }
}

fn document(src: &str) -> Result<DocumentMut, String> {
    src.parse::<DocumentMut>()
        .map_err(|_| "Invalid TOML in config.toml".to_owned())
}

fn configured(src: &str) -> Result<String, String> {
    let doc = document(src)?;
    let Some(font) = doc.get("font") else {
        return Ok(String::new());
    };

    let table = font
        .as_table_like()
        .ok_or("Expected [font] in config.toml")?;

    match table.get("path") {
        None => Ok(String::new()),
        Some(p) => p
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| "font.path must be a string".into()),
    }
}

fn save_choice(file: &Path, path: &str) -> Result<String, String> {
    let mut doc = document(&read_config(file)?)?;
    if !doc.contains_key("font") {
        doc["font"] = Item::Table(Table::new());
    }

    let table = doc["font"]
        .as_table_like_mut()
        .ok_or("Expected [font] in config.toml")?;

    table.insert("path", value(path));

    write_document(file, &doc)
}

fn write_document(file: &Path, doc: &DocumentMut) -> Result<String, String> {
    let src = doc.to_string();
    let parent = file.parent().ok_or("No config directory")?;

    fs::create_dir_all(parent).map_err(|e| e.to_string())?;

    let tmp = file.with_extension(format!("toml.{}.tmp", std::process::id()));

    fs::write(&tmp, &src)
        .and_then(|_| fs::rename(&tmp, file))
        .map_err(|e| format!("Cannot save configuration: {e}"))?;
    Ok(src)
}

fn system_match(name: &str) -> Option<PathBuf> {
    let out = Command::new("fc-match")
        .args(["-f", "%{file}", name])
        .output()
        .ok()?;

    if !out.status.success() {
        return None;
    }

    Some(PathBuf::from(String::from_utf8(out.stdout).ok()?))
}

fn load(rl: &mut RaylibHandle, th: &RaylibThread, path: &Path, size: i32) -> Option<Font> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if !matches!(ext.as_str(), "ttf" | "otf") || !path.is_file() {
        return None;
    }

    let bytes = fs::read(path).ok()?;
    let face = ttf_parser::Face::parse(&bytes, 0).ok()?;
    if !(32u8..=126).all(|n| face.glyph_index(n as char).is_some()) {
        return None;
    }

    let font = rl
        .load_font_from_memory(th, &format!(".{ext}"), &bytes, size, None)
        .ok()?;

    let raw: &raylib::ffi::Font = font.as_ref();

    unsafe {
        if raw.texture.id == raylib::ffi::GetFontDefault().texture.id {
            // The default texture belongs to raylib, not to this application.
            std::mem::forget(font);
            return None;
        }
        raylib::ffi::SetTextureFilter(
            raw.texture,
            raylib::ffi::TextureFilter::TEXTURE_FILTER_BILINEAR as i32,
        );
    }

    Some(font)
}

fn resolve(
    rl: &mut RaylibHandle,
    th: &RaylibThread,
    name: &str,
) -> Result<(Font, PathBuf), String> {
    if name.is_empty() {
        let paths = [
            system_match("sans-serif"),
            Some("/usr/share/fonts/TTF/DejaVuSans.ttf".into()),
            Some("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf".into()),
            Some("DejaVuSans.ttf".into()),
        ];

        for p in paths.into_iter().flatten() {
            if let Some(f) = load(rl, th, &p, 32) {
                return Ok((f, p));
            }
        }

        return Err("No usable system font. Set [font] path in ~/.config/wr/config.toml".into());
    }

    let p = if let Some(rest) = name.strip_prefix("~/") {
        PathBuf::from(std::env::var_os("HOME").ok_or("HOME is unset")?).join(rest)
    } else {
        PathBuf::from(name)
    };

    if !p.is_absolute() {
        return Err("Use an absolute font path or ~/".into());
    }

    load(rl, th, &p, 32)
        .map(|f| (f, p))
        .ok_or_else(|| "Cannot load font. Choose a readable TTF or OTF with ASCII glyphs.".into())
}

pub fn wordmark(rl: &mut RaylibHandle, th: &RaylibThread) -> Option<Font> {
    load(rl, th, &system_match("DejaVu Serif:style=Bold Italic")?, 36)
}

impl Fonts {
    pub fn save_preferences(&self, old: Preferences, new: Preferences) -> Result<(), String> {
        let mut doc = document(&read_config(&self.config)?)?;
        new.merge(&mut doc, old)?;
        write_document(&self.config, &doc)?;
        Ok(())
    }

    pub fn new(rl: &mut RaylibHandle, th: &RaylibThread, prefs: &mut Preferences) -> (Self, Font) {
        let config = PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| ".".into()))
            .join(".config/wr/config.toml");

        let initialize = || -> Result<String, String> {
            let src = read_config(&config)?;
            let mut doc = document(&src)?;

            *prefs = prefs.read(&doc)?;

            if !doc.contains_key("font") {
                doc["font"] = Item::Table(Table::new());
                doc["font"]["path"] = value("");
            }

            prefs.merge(&mut doc, *prefs)?;

            if src == doc.to_string() {
                Ok(src)
            } else {
                write_document(&config, &doc)
            }
        };

        let mut initialize = initialize;
        let (previous, mut notice) = match initialize() {
            Ok(src) => (Ok(src), String::new()),
            Err(e) => (read_config(&config), e),
        };

        let (font, active) = previous
            .clone()
            .and_then(|s| configured(&s))
            .and_then(|p| resolve(rl, th, &p))
            .unwrap_or_else(|err| {
                notice = format!("{err} Using fallback.");
                resolve(rl, th, "").unwrap_or_else(|msg| panic!("{msg}"))
            });
        (
            Self {
                config,
                previous,
                poll: Instant::now(),
                picker: None,
                reset: false,
                active,
                notice,
            },
            font,
        )
    }

    pub fn choose(&mut self) {
        if self.picker.is_some() {
            return;
        }

        let (tx, rx) = mpsc::channel();
        self.picker = Some(rx);

        thread::spawn(move || {
            let choice = rfd::FileDialog::new()
                .set_title("Choose interface font")
                .add_filter("TrueType and OpenType fonts", &["ttf", "otf", "TTF", "OTF"])
                .pick_file()
                .map(|p| {
                    p.into_os_string()
                        .into_string()
                        .map_err(|_| "Font path must be UTF-8".to_owned())
                })
                .transpose();
            let _ = tx.send(choice);
        });
    }

    pub fn reset(&mut self) {
        self.reset = true;
    }

    // Only the dialog runs on a worker. Load and replace GPU textures between frames.
    pub fn update(
        &mut self,
        rl: &mut RaylibHandle,
        th: &RaylibThread,
        font: &mut Font,
        prefs: &mut Preferences,
    ) -> Option<String> {
        let mut save = false;
        let request = if let Some(rx) = &self.picker {
            let result = match rx.try_recv() {
                Ok(r) => r,
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(_) => Err("Font picker closed unexpectedly".into()),
            };

            self.picker = None;
            save = true;

            match result {
                Ok(None) => return None,
                Ok(Some(p)) => Ok(p),
                Err(e) => Err(e),
            }
        } else if std::mem::take(&mut self.reset) {
            save = true;
            Ok(String::new())
        } else {
            if self.poll.elapsed() < Duration::from_millis(500) {
                return None;
            }

            self.poll = Instant::now();

            let src = read_config(&self.config);

            if self.previous == src {
                return None;
            }

            let old_font = self.previous.as_ref().ok().and_then(|s| configured(s).ok());
            self.previous = src.clone();

            let parsed = src.and_then(|s| {
                let doc = document(&s)?;
                *prefs = prefs.read(&doc)?;
                configured(&s)
            });

            if let Ok(name) = &parsed {
                if old_font.as_ref() == Some(name) {
                    return None;
                }
            }

            parsed
        };

        let result = request.and_then(|name| {
            let (new_font, path) = resolve(rl, th, &name)?;
            if save {
                let src = save_choice(&self.config, &name)?;
                if let Ok(updated) = document(&src).and_then(|doc| prefs.read(&doc)) {
                    *prefs = updated;
                }
                self.previous = Ok(src);
            }

            *font = new_font;
            self.active = path;
            Ok(())
        });

        self.notice = match result {
            Ok(()) => "Font applied".into(),
            Err(msg) => msg,
        };

        Some(self.notice.clone())
    }
}
