//! Cambiavoce: an RVC voice changer, live, with BACKCORD's look. Any .pth
//! voice (v1 or v2, 32/40/48 kHz) and its .index, on the graphics card
//! through ONNX Runtime and DirectML.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod addestra;
mod beatrice;
mod dati;
mod engine;
mod faiss;
mod hotkey;
mod indice;
mod pth;
mod resample;
#[cfg(test)]
mod riprese;
mod vein;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use backcord_iced_kit::{
    controls::{Kind, action, choices, choices_within, slider},
    fonts,
    widgets::scroll_view,
    form::{self, switch},
    icons::Icons,
    look::Look,
    theme::Theme,
};
use iced::widget::{Space, button, column, container, row, text};
use iced::{Alignment, Border, Color, Element, Length, Padding, Size, Subscription, Task};

/// The blocks offered by name, in ms, and their names.
const MODES: [u16; 4] = [40, 80, 100, 160];
const MODE_NAMES: [&str; MODES.len()] = ["Veloce", "Equilibrato", "Nitido", "Pulito"];

/// Starting up empties the output once or twice: not counted.
const SETTLING: Duration = Duration::from_secs(3);

/// The times the sound broke off (engine::GAPS: the output or headphones
/// ran dry; engine::DROPS: sound thrown away because too much had piled
/// up), counted since the voice in use went live.
#[derive(Default)]
struct Dropouts {
    /// The voice and block live now, and since when.
    live: Option<((Option<String>, u16), Instant)>,
    /// The engine's count once settled.
    base: Option<u64>,
    count: u64,
    last: Option<Instant>,
}

impl Dropouts {
    /// What's live now (None while off or loading) and the engine's count.
    /// Another voice or block starts the count again: changing leaves a gap.
    fn update(&mut self, live: Option<(Option<String>, u16)>, total: u64, now: Instant) {
        if live.as_ref() != self.live.as_ref().map(|l| &l.0) {
            *self = Self { live: live.map(|l| (l, now)), ..Self::default() };
        }
        let Some((_, since)) = &self.live else { return };
        if now.duration_since(*since) < SETTLING {
            return;
        }
        let count = total.saturating_sub(*self.base.get_or_insert(total));
        if count > self.count {
            self.last = Some(now);
        }
        self.count = count;
    }

    fn words(&self, now: Instant) -> String {
        let Some(last) = self.last else {
            return "Interruzioni dell'audio da quando questa voce è partita: nessuna.".to_owned();
        };
        let secs = now.duration_since(last).as_secs();
        let ago = if secs < 60 { format!("{secs} s") } else { format!("{} min", secs / 60) };
        format!("Interruzioni dell'audio da quando questa voce è partita (uscita e cuffie): {}, l'ultima {ago} fa.", self.count)
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Saved {
    voice: Option<String>,
    /// The chosen voice's own settings, on the same level in the file: one
    /// from before each voice had its own loads as the chosen voice's.
    #[serde(flatten)]
    own: VoiceSettings,
    /// The other voices' settings, by file name. A voice deleted keeps
    /// them, for when it comes back.
    per_voice: BTreeMap<String, VoiceSettings>,
    input: Option<String>,
    output: Option<String>,
    monitor_device: Option<String>,
    on: bool,
    monitor: bool,
    block: u16,
    gate: i8,
    hotkey: u8,
    /// 0 live, 1 training.
    tab: u8,
    train_name: String,
    train_dir: Option<String>,
    train_v1: bool,
    train_sr: u32,
    train_epochs: u32,
    /// 0: as the card's memory suggests.
    train_batch: u32,
    /// Beatrice's batch; 0: as the card's memory suggests.
    train_batch_bea: u32,
    train_save_every: u32,
    /// Not kept between runs: left on, every training after would throw
    /// its progress away.
    #[serde(skip)]
    train_fresh: bool,
    /// 0 all the PC, 1 balanced, 2 light.
    train_mode: u8,
    /// The pre-trained model to start from, an index in addestra::BASES.
    train_base: usize,
    /// Stop by itself once the voice stops improving.
    train_auto: bool,
    /// 0 RVC, 1 Beatrice.
    train_engine: u8,
    /// Beatrice's training steps.
    train_steps: u32,
    /// The live tab's less common controls shown.
    advanced: bool,
    /// The training's less common settings shown.
    train_advanced: bool,
    /// The first setup box on the live tab put away.
    first_run_done: bool,
}

/// What each voice remembers for itself; the defaults are what a voice
/// never used before starts from, RVC or Beatrice.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct VoiceSettings {
    key: i8,
    /// An index chosen by hand: a path, or "" for none; absent, the one
    /// beside the voice with its name.
    index: Option<String>,
    /// Also how close Beatrice keeps to its voice.
    index_rate: u8,
    protect: u8,
    volume: u16,
    /// How much the microphone's loudness is followed, 0 to 100.
    loudness: u8,
    /// Beatrice voices: the formant shift in half semitones.
    formant: i8,
    /// Which voice of a Beatrice model with several.
    speaker: i64,
    eq_on: bool,
    /// Each band's sliders: frequency, gain and Q, as positions.
    eq: Vec<[u8; 3]>,
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Self {
            key: 0,
            index: None,
            index_rate: 50,
            protect: 33,
            volume: 100,
            loudness: 0,
            formant: 0,
            speaker: 0,
            eq_on: false,
            eq: eq_default(),
        }
    }
}

impl VoiceSettings {
    /// Every value back within its range, whatever the file held.
    fn normalize(&mut self) {
        self.key = self.key.clamp(-24, 24);
        self.index_rate = self.index_rate.min(100);
        self.protect = self.protect.min(50);
        self.volume = self.volume.min(200);
        self.loudness = self.loudness.min(100);
        self.formant = self.formant.clamp(-4, 4);
        self.speaker = self.speaker.max(0);
        if self.eq.len() != 5 {
            self.eq = eq_default();
        }
    }

    /// An index chosen by hand and gone since gives way to the one beside
    /// the voice; true if it did.
    fn drop_lost_index(&mut self, exists: impl Fn(&std::path::Path) -> bool) -> bool {
        let lost = self.index.as_ref().is_some_and(|i| !i.is_empty() && !exists(std::path::Path::new(i)));
        if lost {
            self.index = None;
        }
        lost
    }
}

impl Saved {
    /// Chooses another voice: the old one's settings are put away and the
    /// new one's taken out, or the defaults if it has none yet; what was
    /// set before there was any voice goes to the first one. False, and
    /// nothing done, if it's the voice already chosen.
    fn switch(&mut self, voice: Option<String>) -> bool {
        if voice == self.voice {
            return false;
        }
        let next = voice.as_ref().and_then(|v| self.per_voice.remove(v)).unwrap_or_else(|| {
            if self.voice.is_none() {
                // An index or a speaker only makes sense for its own voice.
                VoiceSettings { index: None, speaker: 0, ..self.own.clone() }
            } else {
                VoiceSettings::default()
            }
        });
        let before = std::mem::replace(&mut self.own, next);
        if let Some(old) = std::mem::replace(&mut self.voice, voice) {
            self.per_voice.insert(old, before);
        }
        true
    }
}

/// The equalizer's bands as they start: shelf at 80 Hz, peaks at 250 Hz,
/// 1 kHz and 4 kHz, shelf at 10 kHz, all flat.
fn eq_default() -> Vec<[u8; 3]> {
    vec![[20, 24, 24], [37, 24, 34], [57, 24, 34], [77, 24, 34], [90, 24, 24]]
}

fn eq_freq(v: u8) -> f32 {
    20.0 * 1000f32.powf(f32::from(v.min(100)) / 100.0)
}

fn eq_gain(v: u8) -> f32 {
    (f32::from(v.min(48)) - 24.0) / 2.0
}

fn eq_q(v: u8) -> f32 {
    0.3 * (10.0f32 / 0.3).powf(f32::from(v.min(100)) / 100.0)
}

fn hz(f: f32) -> String {
    if f >= 1000.0 { format!("{:.1} kHz", f / 1000.0) } else { format!("{f:.0} Hz") }
}

impl Default for Saved {
    fn default() -> Self {
        Self {
            voice: None,
            own: VoiceSettings::default(),
            per_voice: BTreeMap::new(),
            input: None,
            output: None,
            monitor_device: None,
            on: false,
            monitor: false,
            block: 80,
            gate: -55,
            hotkey: 1,
            tab: 0,
            train_name: String::new(),
            train_dir: None,
            train_v1: false,
            train_sr: 40_000,
            train_epochs: 200,
            train_batch: 0,
            train_batch_bea: 0,
            train_save_every: 25,
            train_fresh: false,
            train_mode: 1,
            train_base: 2,
            train_auto: true,
            train_engine: 0,
            train_steps: 10_000,
            advanced: false,
            train_advanced: false,
            first_run_done: false,
        }
    }
}

fn settings_path() -> PathBuf {
    engine::data_dir().join("impostazioni.json")
}

/// The settings saved, or the defaults; a file that can't be read is kept
/// aside as impostazioni.json.bak rather than written over.
/// The bool: whether the file may be written; false when it's there but
/// couldn't be read (locked by another program), so it isn't lost.
fn load_settings() -> (Saved, bool) {
    let path = settings_path();
    let mut tries = 0;
    let bytes = loop {
        match std::fs::read(&path) {
            Ok(bytes) => break bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (Saved::default(), true),
            Err(_) if tries < 5 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(_) => return (Saved::default(), false),
        }
    };
    match serde_json::from_slice(&bytes) {
        Ok(saved) => (saved, true),
        Err(_) => {
            // An older copy kept aside isn't written over.
            let mut bak = path.with_extension("json.bak");
            if bak.exists() {
                let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
                bak = path.with_extension(format!("json.{secs}.bak"));
            }
            let _ = std::fs::rename(&path, bak);
            (Saved::default(), true)
        }
    }
}

/// Every value back within its range, whatever the file held.
fn normalize(s: &mut Saved) {
    s.own.normalize();
    s.per_voice.values_mut().for_each(VoiceSettings::normalize);
    s.gate = s.gate.clamp(-90, -20);
    s.hotkey = s.hotkey.min((hotkey::NAMES.len() - 1) as u8);
    s.block = s.block.clamp(20, 300);
    s.tab = s.tab.min(1);
    if ![32_000, 40_000, 48_000].contains(&s.train_sr) {
        s.train_sr = 40_000;
    }
    s.train_epochs = s.train_epochs.clamp(10, 1000);
    s.train_batch = s.train_batch.min(32);
    s.train_batch_bea = s.train_batch_bea.min(16);
    s.train_save_every = s.train_save_every.clamp(5, 100);
    s.train_mode = s.train_mode.min(2);
    s.train_base = s.train_base.min(addestra::BASES.len() - 1);
    s.train_engine = s.train_engine.min(1);
    s.train_steps = s.train_steps.clamp(1000, 30_000);
}

/// Beatrice's batch for a card's memory (MB): 8 uses about 9 GB.
fn beatrice_batch(memory_mb: Option<u32>) -> u32 {
    memory_mb.map_or(4, |m| if m >= 14_000 { 8 } else { 4 })
}

/// A name in voci not yet taken: "name.ext", else "name (2).ext", "name (3).ext"…
fn free_name(dir: &std::path::Path, stem: &str, ext: &str) -> String {
    let dot = if ext.is_empty() { String::new() } else { format!(".{ext}") };
    let first = format!("{stem}{dot}");
    if !dir.join(&first).exists() {
        return first;
    }
    (2..)
        .map(|n| format!("{stem} ({n}){dot}"))
        .find(|name| !dir.join(name).exists())
        .unwrap_or(first)
}

/// Copies a folder and everything in it.
fn copy_dir(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

fn voices_dir() -> PathBuf {
    engine::home().join("voci")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drop {
    Voice,
    Input,
    Output,
    Monitor,
    Hotkey,
    Speaker,
}

#[derive(Clone, Copy, Debug)]
enum TrainKnob {
    Epochs,
    Batch,
    SaveEvery,
    Steps,
}

#[derive(Clone, Copy, Debug)]
enum Knob {
    Key,
    Block,
    Index,
    Protect,
    Volume,
    Loudness,
    Gate,
    Formant,
}

#[derive(Clone, Debug)]
enum Message {
    EqOn(bool),
    /// A band, which slider (0 frequency, 1 gain, 2 Q) and the position.
    Eq(usize, usize, u32),
    EqReset,
    On(bool),
    Monitor(bool),
    Mode(usize),
    Set(Knob, u32),
    /// A slider let go: what it was last set to is kept. No value with it:
    /// it would be the last drawn one, old after a quick flick.
    Released(Knob),
    EqReleased,
    Toggle(Drop),
    /// A list's entry, with the name it showed: a list changed meanwhile
    /// doesn't pick another one.
    Pick(Drop, usize, String),
    AddVoice,
    Added(Vec<PathBuf>),
    /// The voices copied, off the window's thread: the first voice and
    /// what couldn't be copied.
    Copied(Option<String>, Vec<String>),
    AddBeatrice,
    BeatricePicked(Option<PathBuf>),
    /// A Beatrice voice copied: its name in voci, or why not.
    BeatriceCopied(Result<String, String>),
    PickIndex,
    IndexPicked(Option<PathBuf>),
    NoIndex,
    AutoIndex,
    OpenFolder,
    Refresh,
    Tick,
    Tab(usize),
    TrainName(String),
    PickDataset,
    DatasetPicked(Option<PathBuf>),
    TrainVersion(usize),
    TrainRate(usize),
    TrainSet(TrainKnob, u32),
    TrainFresh(bool),
    Setup,
    /// With the model (true) or the index only.
    Train(bool),
    StopTrain,
    OpenPath(PathBuf),
    TrainMode(usize),
    Pause(bool),
    TrainBase(usize),
    TrainAuto(bool),
    TrainEngine(usize),
    SetupBeatrice,
    TrainAdvanced(bool),
    Advanced(bool),
    Guide(bool),
    /// The voice's pitch in semitones, from a preset.
    KeyPreset(i8),
    /// Choose a voice just trained and go live.
    UseVoice(String),
    /// A folder of recordings counted: the folder, its line and minutes.
    DatasetCounted(String, String, f64),
    /// The graphics card found, off the window's thread.
    Gpu(Option<(String, u32)>),
    /// The microphones and outputs found, off the window's thread; None if
    /// they couldn't be listed.
    Devices(Option<(Vec<String>, Vec<String>)>),
    /// Try the graphics card again, after it failed.
    RetryGpu,
    /// A web page, in the default browser.
    OpenUrl(String),
    /// The first setup box put away.
    FirstRunDone,
}

struct App {
    saved: Saved,
    theme: Theme,
    icons: Icons,
    /// The blood of the header, and the heart beside the state.
    header_blood: vein::Vein,
    heart: vein::Vein,
    /// Blood that stays: under the header, on the sidebar, at the bottom, on
    /// the voices, on the switch's panel, on the guide and on the box first
    /// in the page.
    dried: [vein::Vein; 7],
    open: Option<Drop>,
    voices: Vec<String>,
    inputs: Vec<String>,
    outputs: Vec<String>,
    /// The training jobs seen ending.
    seen_finished: u64,
    /// The NVIDIA card and its memory (MB), if there's one.
    gpu: Option<(String, u32)>,
    /// What's in the chosen recordings' folder.
    dataset_info: String,
    /// Minutes of recordings in the chosen folder.
    dataset_minutes: f64,
    /// The short guide shown at the top.
    guide: bool,
    /// The chosen Beatrice voice's speakers, read once per voice.
    speakers: std::cell::RefCell<(String, Vec<String>)>,
    /// Why the last voice added couldn't be copied, for the user.
    add_error: String,
    /// The last job started was a setup, not a training.
    last_setup: bool,
    /// The index found beside the voice, read once per voice.
    index_cache: std::cell::RefCell<Option<(String, Option<PathBuf>)>>,
    /// The training environments as last read: RVC ready and what it has,
    /// Beatrice ready and what it has.
    env: (bool, String, bool, String),
    /// The microphone's level bar has moved since the start.
    mic_seen: bool,
    /// The first setup box was due at the start: kept for the session, so
    /// it can say all is ready once an output is chosen.
    first_run: bool,
    /// The settings file may be written (it wasn't unreadable at the start).
    can_save: bool,
    /// A voice is being copied into voci.
    copying: bool,
    /// The devices have been listed once: a chosen one missing is gone.
    devices_listed: bool,
    /// The last job started made only the index.
    last_index_only: bool,
    /// The interruptions of the sound since going live.
    dropouts: Dropouts,
}

/// The look: black and blood. Red is what's chosen, lit or live; orange only
/// what went wrong.
fn sanguigno() -> Theme {
    let c = |hex: u32| Color::from_rgb8((hex >> 16) as u8, (hex >> 8) as u8, hex as u8);
    let a = |hex: u32, alpha: f32| Color { a: alpha, ..c(hex) };
    let mut t = Theme::new("sangue", true);
    t.rail = c(0x0a0a0a);
    t.sidebar = c(0x121010);
    t.panel = c(0x121010);
    t.chat = c(0x0a0a0a);
    t.stage = c(0x0a0a0a);
    t.raised = c(0x1c1717);
    t.field = c(0x231d1d);
    t.sunken = c(0x181313);
    t.hover = c(0x2e2526);
    t.active = c(0x5a1426);
    t.row_hover = c(0x1c1717);
    t.line = c(0x2b2122);
    t.edge = c(0x1f1919);
    t.outline = c(0x4b3437);
    t.outline_chat = c(0x34282a);
    t.outline_field = c(0x4b3a3d);
    t.text = c(0xf8f2f0);
    t.secondary = c(0xd2c8c6);
    t.muted = c(0x9d918f);
    t.faint = c(0x73686a);
    t.accent = c(0xdc1f3a);
    t.accent_hover = c(0xe02f4a);
    t.on_accent = c(0xfff6f0);
    t.accent_soft = a(0xdc1f3a, 0.16);
    t.danger = c(0x43241a);
    t.danger_hover = c(0x6a3417);
    t.on_danger = c(0xffffff);
    t.live = c(0xdc1f3a);
    t.loud = c(0xffc21f);
    t.link = c(0xff93ae);
    t.button_default = c(0x241d1e);
    t.button_default_hover = c(0x402a2e);
    t.overlay = c(0xffffff);
    t.shimmer = a(0xffffff, 0.06);
    t.reply_spine = c(0x94142b);
    t.tooltip = c(0x1a1414);
    t.avatar = c(0x271e20);
    t.mention = c(0xff93ae);
    t.danger_text = c(0xffa04a);
    t.mention_highlight = a(0xdc1f3a, 0.12);
    t.reply_highlight = a(0xdc1f3a, 0.18);
    t.search_highlight = a(0xf4475f, 0.35);
    t.dim = a(0x000000, 0.7);
    t.scrollbar = a(0xffd8de, 0.18);
    t.scrollbar_hover = a(0xff93ae, 0.5);
    t.idle = c(0xd2c8c6);
    t.dnd = c(0xd2c8c6);
    t.code_keyword = c(0xff93ae);
    t.code_string = c(0xd2c8c6);
    t.code_comment = c(0x9d918f);
    t.code_literal = c(0xffcfd6);
    t.code_meta = c(0xb8adab);
    t.code_added = c(0xf8f2f0);
    t.code_removed = c(0xa59a98);
    t.worked_out()
}

/// The words on what is on right now.
const LIVE: Color = Color::from_rgb8(0xff, 0x6f, 0x86);

/// A part's title: plain, a little bigger than the text.
fn section<'a>(theme: &Theme, title: impl text::IntoFragment<'a>) -> Element<'a, Message> {
    text(title).size(15).color(theme.text).into()
}

/// What something does, under it: small and grey.
fn hint<'a>(theme: &Theme, words: impl text::IntoFragment<'a>) -> Element<'a, Message> {
    text(words).size(12.5).color(theme.muted).width(Length::Fill).into()
}

/// A framed box blood has run on.
fn wet<'a>(theme: &Theme, vein: &'a vein::Vein, body: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    vein::dried(vein, (4.0, 0.0), 6.0, boxed(theme, body))
}

/// The heart beside a state, as tall as the room there is: what the page
/// holds besides takes about `used` of the window's height.
fn heart<'a>(vein: &'a vein::Vein, window: Size, used: f32) -> Element<'a, Message> {
    // Beside it the words keep 260: the sidebar, its line, the page's edges
    // and the gap take 435 of the width.
    let wide = ((window.width - 435.0 - 260.0 - 16.0) / 0.89 + 6.0) * 1.23 / 0.92;
    let tall = (window.height - used).min(wide).clamp(92.0, 340.0).floor();
    // From its tip to the arteries' ends it's 1.23 of its size; under the
    // tip there's room for a drop to fall.
    let size = tall * 0.92 / 1.23 - 6.0;
    let wide = (size * 0.89 + 16.0).ceil();
    let look = blood_vicini::sangue::Look {
        film: 0.0,
        drops: 0.8,
        heart: (wide / 2.0 + size * 0.012, 7.0 + size * 0.73),
        size,
        cell: if tall < 150.0 { 1.0 } else { 2.0 },
        ..Default::default()
    };
    vein::over(vein, look, Space::new().width(wide).height(tall)).into()
}

/// A framed box.
fn boxed<'a>(theme: &Theme, body: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    let line = theme.outline;
    container(body)
        .padding(14)
        .width(Length::Fill)
        .style(move |_| container::Style {
            border: Border { color: line, width: 1.0, radius: 6.0.into() },
            ..container::Style::default()
        })
        .into()
}

fn ground<'a>(body: impl Into<Element<'a, Message>>, fill: Color) -> iced::widget::Container<'a, Message> {
    container(body).style(move |_| container::Style {
        background: Some(fill.into()),
        ..container::Style::default()
    })
}

const HELP_LIVE: &str = "1. Scegli una voce dall'elenco. Non ne hai? «Aggiungi voce…» per un file .pth, oppure addestrane una nella scheda «Addestra una voce».\n2. A destra scegli il tuo microfono e dove mandare la voce. Per Discord serve un cavo virtuale (VB-Audio Virtual Cable, gratuito): qui scegli «CABLE Input», in Discord come microfono «CABLE Output».\n3. Premi «Accendi il cambiavoce» in basso a destra, oppure la scorciatoia da tastiera.\n4. Voce troppo acuta o troppo grave? A destra, in «Da che voce parti?», scegli il caso tuo.\nSe la voce va a scatti, in «Ritardo» scegli «Pulito». Tutte le scelte vengono ricordate.";

const HELP_TRAIN: &str = "1. La prima volta premi «Prepara l'ambiente»: scarica quello che serve (qualche GB), una volta sola.\n2. Scrivi un nome per la voce e scegli la cartella con le registrazioni: solo quella voce, senza musica né altre persone. Meglio 10-30 minuti.\n3. A destra le impostazioni: quelle già scelte vanno bene quasi sempre.\n4. Premi «Addestra la voce» in basso a destra e aspetta: vedi quanto manca. Puoi mettere in pausa o fermare senza perdere niente.\nAlla fine la voce compare nell'elenco della scheda «Dal vivo».";

/// What a folder of recordings holds, in a line.
fn dataset_summary(dir: &std::path::Path) -> (String, f64) {
    let files = dati::audio_files(dir);
    let bytes: u64 = files.iter().filter_map(|f| std::fs::metadata(f).ok()).map(|m| m.len()).sum();
    if files.is_empty() {
        ("Nessun audio in questa cartella.".to_owned(), 0.0)
    } else {
        let minutes = files.iter().map(|f| dati::duration(f)).sum::<f64>() / 60.0;
        (format!("{} file audio, {:.0} MB, circa {:.1} minuti (pause comprese).", files.len(), bytes as f64 / 1e6, minutes), minutes)
    }
}

/// Runs slow work (files, other programs, devices) on its own thread, so
/// the window doesn't freeze meanwhile; None if it panicked (a damaged
/// file, a driver), so the window goes on.
fn off_thread<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> impl std::future::Future<Output = Option<T>> {
    let (tx, rx) = iced::futures::channel::oneshot::channel();
    std::thread::spawn(move || {
        let _ = tx.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).ok());
    });
    async move { rx.await.ok().flatten() }
}

/// The training environments' state: RVC ready and what it has, Beatrice
/// ready and what it has.
fn env_state() -> (bool, String, bool, String) {
    let rvc = addestra::env_ready();
    let bea = addestra::beatrice_ready();
    (
        rvc,
        if rvc { addestra::env_info() } else { String::new() },
        bea,
        if bea { addestra::beatrice_info() } else { String::new() },
    )
}

/// The virtual cable among the outputs: VB-Audio's «CABLE Input» first.
fn virtual_cable(outputs: &[String]) -> Option<&String> {
    let has = |n: &String, w: &str| n.to_lowercase().contains(w);
    outputs
        .iter()
        .find(|n| has(n, "cable") && has(n, "input"))
        .or_else(|| outputs.iter().find(|n| has(n, "cable") || has(n, "vb-audio")))
        .or_else(|| outputs.iter().find(|n| has(n, "virtual")))
}

/// Whether an output's name is a virtual cable's.
fn is_cable(name: &str) -> bool {
    let name = name.to_lowercase();
    ["cable", "vb-audio", "virtual"].iter().any(|w| name.contains(w))
}

/// The microphone Discord must use to hear what goes into a cable: its
/// other end. None when the names don't tell which one it is.
fn cable_mic(output: &str, inputs: &[String]) -> Option<String> {
    let swapped = output.contains("Input").then(|| output.replacen("Input", "Output", 1));
    if let Some(mic) = swapped.as_ref().filter(|m| inputs.contains(m)) {
        return Some(mic.clone());
    }
    // Some cables have the same name at both ends ("Line 1 (Virtual Audio
    // Cable)"), others only the driver's, in brackets, in common.
    if inputs.iter().any(|i| i == output) {
        return Some(output.to_owned());
    }
    let driver = output.find('(').map(|at| &output[at..]);
    let ends: Vec<&String> = inputs.iter().filter(|i| driver.is_some_and(|d| i.ends_with(d))).collect();
    match ends.as_slice() {
        [] => swapped,
        [only] => Some((*only).clone()),
        _ => None,
    }
}

/// What to choose in Discord, with the names of the cable in use, or of
/// the one found.
fn discord_hint(output: Option<&str>, outputs: &[String], inputs: &[String]) -> String {
    let mic = |cable: &str| match cable_mic(cable, inputs) {
        Some(mic) => format!("in Discord, come microfono, scegli «{mic}»."),
        None => format!("in Discord, come microfono, scegli l'altro capo di «{cable}»."),
    };
    if let Some(cable) = output.filter(|o| is_cable(o)) {
        format!("La voce va in «{cable}»: {}", mic(cable))
    } else if let Some(cable) = virtual_cable(outputs) {
        format!("Per Discord: qui come uscita scegli «{cable}»; {}", mic(cable))
    } else {
        "Per Discord serve un cavo virtuale. Con VB-CABLE: qui come uscita «CABLE Input», in Discord come microfono «CABLE Output».".to_owned()
    }
}

/// The line about an RVC voice's index: the choice made by hand, the file
/// in use, how much it's used (Somiglianza, 0 to 100), whether to name the
/// file, and whether the engine left it out.
fn index_words(chosen: Option<&str>, file: Option<&str>, rate: u8, named: bool, rejected: bool) -> String {
    let Some(file) = file else {
        return if chosen == Some("") {
            "Senza index, scelto a mano: la voce somiglia un po' meno."
        } else {
            "Senza index (il file .index che la rende più somigliante): va bene lo stesso, somiglia un po' meno."
        }
        .to_owned();
    };
    let which = if named { format!(": {file}{}", if chosen.is_none() { ", trovato da solo" } else { "" }) } else { String::new() };
    if rejected {
        format!("L'index c'è ma non si può usare (il motivo è in «Stato»): la voce va senza{which}")
    } else if rate == 0 {
        format!("L'index c'è ma non viene usato, perché «Somiglianza alla voce» è a 0%{which}")
    } else if named {
        format!("Index (rende la voce più somigliante){which}")
    } else {
        "Con il suo index: la voce somiglia di più.".to_owned()
    }
}

/// Whether a tick has something to show: each one draws the whole page
/// again. Every second it does anyway, for what isn't looked at here.
fn news() -> bool {
    static LAST: std::sync::Mutex<Option<(Instant, (i32, bool, u8, u64, u32))>> = std::sync::Mutex::new(None);
    let level = engine::LEVEL_DB.load(Ordering::Relaxed);
    let job = addestra::snapshot();
    let seen = (
        // Behind another window nobody sees the bar move.
        if vein::in_front() { level } else { 0 },
        engine::ON.load(Ordering::Relaxed),
        engine::STATE.load(Ordering::Relaxed),
        job.finished,
        job.progress.map_or(0, f32::to_bits),
    );
    let Ok(mut last) = LAST.lock() else { return true };
    let now = Instant::now();
    let due = last.as_ref().is_none_or(|(at, was)| *was != seen || now.saturating_duration_since(*at) >= Duration::from_secs(1));
    if due {
        *last = Some((now, seen));
    }
    due
}

/// A progress bar: the accent over the sunken ground.
fn bar<'a>(theme: &Theme, p: f32) -> Element<'a, Message> {
    let done = (p.clamp(0.0, 1.0) * 1000.0).round() as u16;
    // Dark where it comes from, fresh where it gets to.
    let blood = iced::gradient::Linear::new(iced::Degrees(90.0)).add_stop(0.0, theme.reply_spine).add_stop(1.0, theme.accent_hover);
    let ground = theme.field;
    let fill = container(Space::new())
        .width(Length::FillPortion(done.max(1)))
        .height(8)
        .style(move |_| container::Style {
            background: Some(iced::Background::Gradient(blood.into())),
            border: Border::default().rounded(4),
            ..container::Style::default()
        });
    let rest = container(Space::new()).width(Length::FillPortion((1000 - done).max(1))).height(8);
    container(row![fill, rest])
        .width(Length::Fill)
        .style(move |_| container::Style {
            background: Some(ground.into()),
            border: Border::default().rounded(4),
            ..container::Style::default()
        })
        .into()
}

/// The microphones and outputs, off the window's thread.
fn list_devices() -> Task<Message> {
    Task::perform(off_thread(engine::audio::names), |found| Message::Devices(found.flatten()))
}

/// Copies the voices and indexes chosen into voci (slow: big files, maybe
/// from a USB stick, so off the window's thread): the first voice, and
/// what couldn't be copied.
fn copy_voices(files: Vec<PathBuf>) -> (Option<String>, Vec<String>) {
    let dir = voices_dir();
    let _ = std::fs::create_dir_all(&dir);
    let inside = |f: &PathBuf| {
        f.parent().and_then(|p| std::fs::canonicalize(p).ok()).is_some_and(|p| std::fs::canonicalize(&dir).is_ok_and(|d| d == p))
    };
    let is_pth = |f: &PathBuf| f.extension().is_some_and(|e| e.eq_ignore_ascii_case("pth"));
    // The voices first, so that with a single voice renamed its
    // index can follow it under the same name.
    let (pths, others): (Vec<PathBuf>, Vec<PathBuf>) = files.into_iter().partition(|f| is_pth(f));
    let single = pths.len() == 1;
    let mut renamed: Option<String> = None;
    let mut first_pth = None;
    let mut failed = Vec::new();
    for file in pths.iter().chain(&others) {
        let Some(name) = file.file_name().map(|n| n.to_string_lossy().into_owned()) else { continue };
        let target = if inside(file) {
            name.clone()
        } else {
            let stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let ext = file.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default();
            // A name already taken isn't written over: "name (2).pth".
            let target = match &renamed {
                Some(voice) if single && !is_pth(file) => free_name(&dir, voice, &ext),
                _ => free_name(&dir, &stem, &ext),
            };
            if let Err(e) = std::fs::copy(file, dir.join(&target)) {
                let _ = std::fs::remove_file(dir.join(&target));
                failed.push(format!("{name} ({e})"));
                continue;
            }
            if is_pth(file) && target != name {
                renamed = Some(target[..target.len() - ext.len() - 1].to_owned());
            }
            target
        };
        if is_pth(file) && first_pth.is_none() {
            first_pth = Some(target);
        }
    }
    (first_pth, failed)
}

/// Copies a Beatrice voice's folder into voci: its name there, or why not.
fn copy_beatrice(path: PathBuf) -> Result<String, String> {
    let dir = voices_dir();
    let _ = std::fs::create_dir_all(&dir);
    let already = path.parent().and_then(|p| std::fs::canonicalize(p).ok()).is_some_and(|p| std::fs::canonicalize(&dir).is_ok_and(|d| d == p))
        && path.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().ends_with(".beatrice"));
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if already {
        return Ok(name);
    }
    let stem = if name.to_lowercase().ends_with(".beatrice") { name[..name.len() - 9].to_owned() } else { name };
    let stem = if stem.is_empty() { "voce".to_owned() } else { stem };
    let target = free_name(&dir, &stem, "beatrice");
    if let Err(e) = copy_dir(&path, &dir.join(&target)) {
        let _ = std::fs::remove_dir_all(dir.join(&target));
        return Err(format!("Non sono riuscito a copiare la voce Beatrice nella cartella delle voci ({e})."));
    }
    Ok(target)
}

fn list_voices() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(voices_dir())
        .map(|d| {
            d.filter_map(|e| e.ok())
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| {
                    let l = n.to_lowercase();
                    l.ends_with(".pth") || (l.ends_with(".beatrice") && crate::beatrice::is_voice(&voices_dir().join(n)))
                })
                .collect()
        })
        .unwrap_or_default();
    v.sort_by_key(|n| n.to_lowercase());
    v
}

/// The index beside a voice: a .index in voci whose name has the voice's.
fn auto_index(voice: &str) -> Option<PathBuf> {
    let dir = voices_dir();
    let names: Vec<String> = std::fs::read_dir(&dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    let modified = |n: &str| std::fs::metadata(dir.join(n)).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
    index_for(voice, &names, modified).map(|n| dir.join(n))
}

/// A voice's name (in lower case) without the tag a training leaves at its
/// end: "_300e_11100s" or "_e500_s3500"; None if it has none.
fn without_training_tag(stem: &str) -> Option<&str> {
    let number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let count = |s: &str, unit: char| s.strip_prefix(unit).or_else(|| s.strip_suffix(unit)).is_some_and(number);
    let (rest, steps) = stem.rsplit_once('_')?;
    let (name, epochs) = rest.rsplit_once('_')?;
    (!name.is_empty() && count(epochs, 'e') && count(steps, 's')).then_some(name)
}

/// Which of the files named (voices and indexes) is a voice's index, if
/// any; `modified` tells when a file last changed.
fn index_for<'a>(voice: &str, names: &'a [String], modified: impl Fn(&str) -> std::time::SystemTime) -> Option<&'a str> {
    let lower = voice.to_lowercase();
    if lower.ends_with(".beatrice") {
        return None;
    }
    let stem = lower.strip_suffix(".pth").unwrap_or(&lower);
    let mut found: Vec<(String, &str)> =
        names.iter().map(|n| (n.to_lowercase(), n.as_str())).filter(|(n, _)| n.ends_with(".index")).collect();
    found.sort();
    // The exact ones first ("mario.index", RVC's "added_…_nprobe_1_mario_v2.index",
    // with the version or without), so "mario" doesn't take "mario2"'s or
    // "super_mario"'s.
    let exact = |stem: &str| {
        let whole = format!("{stem}.index");
        let versions = [format!("nprobe_1_{stem}_v1.index"), format!("nprobe_1_{stem}_v2.index")];
        let bare = format!("nprobe_1_{stem}.index");
        found
            .iter()
            .find(|(n, _)| *n == whole)
            // Of a v1 and a v2 the newest, the voice's last training; at
            // the same time the first by name (max_by_key keeps the last).
            .or_else(|| {
                found.iter().rev().filter(|(n, _)| versions.iter().any(|v| n.ends_with(v))).max_by_key(|(_, name)| modified(name))
            })
            .or_else(|| found.iter().find(|(n, _)| n.ends_with(&bare)))
    };
    let starts = |n: &str, stem: &str| n.strip_prefix(stem).is_some_and(|rest| rest.starts_with(['_', '-', ' ', '.']));
    // "fata (2).index" is of "fata (2).pth" when there's one, not fata's:
    // the voice with the longest name it starts with has it.
    let voices: Vec<String> = names.iter().filter_map(|n| n.to_lowercase().strip_suffix(".pth").map(str::to_owned)).collect();
    let of_another = |n: &str| {
        voices
            .iter()
            .flat_map(|v| [Some(v.as_str()), without_training_tag(v)])
            .flatten()
            .any(|other| other.len() > stem.len() && starts(n, other))
    };
    // Then one starting with the name and a separator ("mario_old.index"),
    // then the exact ones for the name without its training tag. Never
    // just the name inside: "ed" would take every "added_…" index.
    exact(stem)
        .or_else(|| {
            found.iter().find(|(n, _)| starts(n, stem) && !of_another(n))
        })
        .or_else(|| without_training_tag(stem).and_then(exact))
        .map(|(_, name)| *name)
}

impl App {
    fn boot() -> (Self, Task<Message>) {
        let (mut saved, can_save) = load_settings();
        normalize(&mut saved);
        let mut app = Self {
            saved,
            theme: sanguigno(),
            icons: Icons::default(),
            header_blood: vein::Vein::default(),
            heart: vein::Vein::default(),
            dried: Default::default(),
            open: None,
            voices: list_voices(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            seen_finished: 0,
            gpu: None,
            dataset_info: String::new(),
            dataset_minutes: 0.0,
            guide: false,
            speakers: std::cell::RefCell::new((String::new(), Vec::new())),
            add_error: String::new(),
            last_setup: false,
            index_cache: std::cell::RefCell::new(None),
            env: env_state(),
            mic_seen: false,
            first_run: false,
            can_save,
            copying: false,
            devices_listed: false,
            last_index_only: false,
            dropouts: Dropouts::default(),
        };
        app.first_run = !app.saved.first_run_done && app.saved.output.is_none();
        app.guide = !settings_path().exists() || app.voices.is_empty();
        let mut tasks = vec![
            Task::perform(off_thread(addestra::nvidia), |g| Message::Gpu(g.flatten())),
            list_devices(),
        ];
        if let Some(d) = app.saved.train_dir.clone() {
            tasks.push(app.count_dataset(d));
        }
        app.keep_voice();
        app.drop_lost_index();
        app.apply_all();
        engine::start();
        (app, Task::batch(tasks))
    }

    /// The voices listed again, and what was read from them forgotten; true
    /// if the index chosen by hand turned out to be gone.
    fn relist(&mut self) -> bool {
        self.voices = list_voices();
        *self.index_cache.get_mut() = None;
        *self.speakers.get_mut() = (String::new(), Vec::new());
        self.drop_lost_index()
    }

    /// Only while the voice is there: with its whole folder away (a disk
    /// unplugged) the choice waits for it to come back.
    fn drop_lost_index(&mut self) -> bool {
        self.saved.voice.as_ref().is_some_and(|v| self.voices.contains(v)) && self.saved.own.drop_lost_index(std::path::Path::exists)
    }

    /// Counts a folder of recordings off the window's thread; meanwhile
    /// the line says so.
    fn count_dataset(&mut self, dir: String) -> Task<Message> {
        self.dataset_info = "Conto le registrazioni…".to_owned();
        self.dataset_minutes = 0.0;
        let path = PathBuf::from(&dir);
        Task::perform(off_thread(move || dataset_summary(&path)), move |counted| {
            let (info, minutes) = counted.unwrap_or_else(|| {
                ("Non riesco a leggere questa cartella: forse c'è un file audio rovinato.".to_owned(), 0.0)
            });
            Message::DatasetCounted(dir.clone(), info, minutes)
        })
    }

    /// The voice chosen, or the first one when it's gone (or none was);
    /// true if it changed.
    fn keep_voice(&mut self) -> bool {
        if self.saved.voice.as_ref().is_some_and(|v| self.voices.contains(v)) {
            return false;
        }
        let first = self.voices.first().cloned();
        let changed = first != self.saved.voice;
        if changed {
            self.choose_voice(first);
        }
        changed
    }

    /// A voice chosen, with its own settings, given to the engine at once;
    /// the same voice again only has its index found again.
    fn choose_voice(&mut self, voice: Option<String>) {
        if !self.saved.switch(voice) {
            self.saved.own.index = None;
        }
        self.drop_lost_index();
        self.apply_voice();
    }

    /// The chosen voice's settings to the engine, all but the index, which
    /// goes with the model.
    fn apply_voice(&self) {
        // Taken apart by name, so one added later can't be forgotten here.
        let VoiceSettings { key, index: _, index_rate, protect, volume, loudness, formant, speaker, eq_on: _, eq: _ } = &self.saved.own;
        engine::KEY.store(i32::from(*key), Ordering::SeqCst);
        engine::INDEX.store((*index_rate).min(100), Ordering::SeqCst);
        engine::PROTECT.store((*protect).min(50), Ordering::SeqCst);
        engine::VOLUME.store(u32::from((*volume).min(200)), Ordering::SeqCst);
        engine::LOUDNESS.store(u32::from((*loudness).min(100)), Ordering::SeqCst);
        engine::FORMANT.store(i32::from((*formant).clamp(-4, 4)), Ordering::SeqCst);
        engine::SPEAKER.store((*speaker).max(0), Ordering::SeqCst);
        self.apply_eq();
    }

    fn index_path(&self) -> Option<PathBuf> {
        match self.saved.own.index.as_deref() {
            Some("") => None,
            Some(path) => Some(PathBuf::from(path)),
            None => {
                // Read once per voice: the view asks for it every frame.
                let voice = self.saved.voice.as_deref()?;
                let mut cache = self.index_cache.borrow_mut();
                if cache.as_ref().is_none_or(|c| c.0 != voice) {
                    *cache = Some((voice.to_owned(), auto_index(voice)));
                }
                cache.as_ref().and_then(|c| c.1.clone())
            }
        }
    }

    fn apply_model(&self) {
        let pth = self.saved.voice.as_ref().map(|v| voices_dir().join(v)).filter(|p| p.exists());
        engine::set_model(pth, self.index_path());
    }

    fn apply_devices(&self) {
        engine::set_devices(
            self.saved.input.clone(),
            self.saved.output.clone(),
            self.saved.monitor_device.clone(),
        );
    }

    fn apply_all(&self) {
        let s = &self.saved;
        engine::ON.store(s.on, Ordering::SeqCst);
        engine::MONITOR.store(s.monitor, Ordering::SeqCst);
        engine::BLOCK_MS.store(u32::from(s.block.clamp(20, 300)), Ordering::SeqCst);
        engine::GATE_DB.store(i32::from(s.gate), Ordering::SeqCst);
        hotkey::set(s.hotkey);
        self.apply_voice();
        self.apply_devices();
        self.apply_model();
    }

    fn apply_eq(&self) {
        let bands = self
            .saved
            .own
            .eq
            .iter()
            .map(|b| (eq_freq(b[0]), eq_gain(b[1]), eq_q(b[2])))
            .collect();
        engine::set_eq(self.saved.own.eq_on, bands);
    }

    fn save(&self) {
        if !self.can_save {
            return;
        }
        let _ = std::fs::create_dir_all(engine::data_dir());
        if let Ok(json) = serde_json::to_vec_pretty(&self.saved) {
            // Written aside and then renamed, so a crash halfway leaves the
            // old file whole.
            let path = settings_path();
            let tmp = path.with_extension("json.tmp");
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            }
        }
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Tab(_)
            | Message::TrainName(_)
            | Message::PickDataset
            | Message::DatasetPicked(_)
            | Message::TrainVersion(_)
            | Message::TrainRate(_)
            | Message::TrainSet(..)
            | Message::TrainFresh(_)
            | Message::TrainBase(_)
            | Message::TrainAuto(_)
            | Message::TrainEngine(_)
            | Message::SetupBeatrice
            | Message::Setup
            | Message::Train(_)
            | Message::StopTrain
            | Message::TrainMode(_)
            | Message::Pause(_)
            | Message::OpenPath(_) => return self.update_training(message),
            Message::EqOn(on) => {
                self.saved.own.eq_on = on;
                self.apply_eq();
            }
            Message::Eq(band, which, v) => {
                if self.saved.own.eq.len() != 5 {
                    self.saved.own.eq = eq_default();
                }
                if let Some(b) = self.saved.own.eq.get_mut(band) {
                    b[which.min(2)] = v.min(100) as u8;
                }
                self.apply_eq();
                return Task::none();
            }
            Message::EqReleased => {}
            Message::Released(Knob::Block) => {
                // Only once let go: each new length rebuilds the graphs on
                // the card, and while dragging that stutters.
                engine::BLOCK_MS.store(u32::from(self.saved.block), Ordering::SeqCst);
            }
            Message::Released(_) => {}
            Message::EqReset => {
                self.saved.own.eq = eq_default();
                self.apply_eq();
            }
            Message::Guide(on) => {
                self.guide = on;
                return Task::none();
            }
            Message::DatasetCounted(dir, info, minutes) => {
                // A folder changed meanwhile: its own count is on the way.
                if self.saved.train_dir.as_deref() == Some(dir.as_str()) {
                    (self.dataset_info, self.dataset_minutes) = (info, minutes);
                }
                return Task::none();
            }
            Message::Gpu(gpu) => {
                self.gpu = gpu;
                return Task::none();
            }
            Message::Devices(found) => {
                if let Some(found) = found {
                    (self.inputs, self.outputs) = found;
                    self.devices_listed = true;
                }
                return Task::none();
            }
            Message::RetryGpu => {
                engine::retry_gpu();
                return Task::none();
            }
            Message::OpenUrl(url) => {
                // Explorer hands a web address to the default browser.
                #[cfg(windows)]
                let _ = std::process::Command::new("explorer").arg(&url).spawn();
                #[cfg(not(windows))]
                let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
                return Task::none();
            }
            Message::FirstRunDone => self.saved.first_run_done = true,
            Message::Advanced(on) => self.saved.advanced = on,
            Message::TrainAdvanced(on) => self.saved.train_advanced = on,
            Message::KeyPreset(k) => {
                self.saved.own.key = k;
                engine::KEY.store(i32::from(k), Ordering::SeqCst);
            }
            Message::UseVoice(v) => {
                self.relist();
                self.choose_voice(Some(v));
                self.saved.tab = 0;
                self.apply_model();
            }
            Message::On(on) => {
                self.saved.on = on;
                engine::ON.store(on, Ordering::SeqCst);
            }
            Message::Monitor(on) => {
                self.saved.monitor = on;
                engine::MONITOR.store(on, Ordering::SeqCst);
            }
            Message::Mode(i) => {
                self.saved.block = MODES[i.min(MODES.len() - 1)];
                engine::BLOCK_MS.store(u32::from(self.saved.block), Ordering::SeqCst);
            }
            Message::Set(knob, v) => {
                let s = &mut self.saved;
                match knob {
                    Knob::Key => {
                        s.own.key = v.min(48) as i8 - 24;
                        engine::KEY.store(i32::from(s.own.key), Ordering::SeqCst);
                    }
                    // The engine has it when the slider is let go.
                    Knob::Block => s.block = (v.clamp(20, 300) / 10 * 10) as u16,
                    Knob::Index => {
                        s.own.index_rate = v.min(100) as u8;
                        engine::INDEX.store(s.own.index_rate, Ordering::SeqCst);
                    }
                    Knob::Protect => {
                        s.own.protect = v.min(50) as u8;
                        engine::PROTECT.store(s.own.protect, Ordering::SeqCst);
                    }
                    Knob::Volume => {
                        s.own.volume = v.min(200) as u16;
                        engine::VOLUME.store(u32::from(s.own.volume), Ordering::SeqCst);
                    }
                    Knob::Loudness => {
                        s.own.loudness = v.min(100) as u8;
                        engine::LOUDNESS.store(u32::from(s.own.loudness), Ordering::SeqCst);
                    }
                    Knob::Formant => {
                        s.own.formant = v.min(8) as i8 - 4;
                        engine::FORMANT.store(i32::from(s.own.formant), Ordering::SeqCst);
                    }
                    Knob::Gate => {
                        s.gate = v.min(70) as i8 - 90;
                        engine::GATE_DB.store(i32::from(s.gate), Ordering::SeqCst);
                    }
                }
                return Task::none();
            }
            Message::Toggle(drop) => {
                self.open = if self.open == Some(drop) { None } else { Some(drop) };
                // A device plugged in since is in the list too, as soon as
                // it's found; until then the list is the last one.
                return match self.open {
                    Some(Drop::Input | Drop::Output | Drop::Monitor) => list_devices(),
                    _ => Task::none(),
                };
            }
            Message::Pick(drop, i, shown) => {
                self.open = None;
                // The entry at i of a list (after `skip` fixed ones), if it's
                // still the one shown; None also for one past the list (a
                // device chosen before and now missing): nothing changes.
                let entry = |list: &Vec<String>, skip: usize| {
                    i.checked_sub(skip).and_then(|j| list.get(j)).filter(|n| **n == shown).cloned()
                };
                match drop {
                    Drop::Voice => {
                        let Some(voice) = entry(&self.voices, 0) else { return Task::none() };
                        // The same voice again: nothing to load, and an index
                        // chosen by hand stays; only a load that failed is
                        // tried again.
                        if self.saved.voice.as_ref() == Some(&voice) {
                            if engine::state() == engine::State::Failed {
                                self.apply_model();
                            }
                            return Task::none();
                        }
                        self.choose_voice(Some(voice));
                        self.apply_model();
                    }
                    Drop::Speaker => {
                        if self.speakers.borrow().1.get(i) != Some(&shown) {
                            return Task::none();
                        }
                        self.saved.own.speaker = i as i64;
                        engine::SPEAKER.store(self.saved.own.speaker, Ordering::SeqCst);
                    }
                    Drop::Input => {
                        self.saved.input = match i {
                            0 => None,
                            _ => match entry(&self.inputs, 1) {
                                Some(name) => Some(name),
                                None => return Task::none(),
                            },
                        };
                        self.apply_devices();
                    }
                    Drop::Output => {
                        self.saved.output = match i {
                            0 => None,
                            1 => Some("*".to_owned()),
                            _ => match entry(&self.outputs, 2) {
                                Some(name) => Some(name),
                                None => return Task::none(),
                            },
                        };
                        self.apply_devices();
                    }
                    Drop::Monitor => {
                        self.saved.monitor_device = match i {
                            0 => None,
                            _ => match entry(&self.outputs, 1) {
                                Some(name) => Some(name),
                                None => return Task::none(),
                            },
                        };
                        self.apply_devices();
                    }
                    Drop::Hotkey => {
                        self.saved.hotkey = i as u8;
                        hotkey::set(self.saved.hotkey);
                    }
                }
            }
            Message::AddVoice => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("Aggiungi una voce RVC (.pth e .index)")
                            .add_filter("Voce RVC", &["pth", "index"])
                            .pick_files()
                            .await
                            .map(|files| files.into_iter().map(|f| f.path().to_owned()).collect())
                            .unwrap_or_default()
                    },
                    Message::Added,
                );
            }
            Message::Added(files) => {
                if files.is_empty() || self.copying {
                    return Task::none();
                }
                self.copying = true;
                self.add_error.clear();
                return Task::perform(off_thread(move || copy_voices(files)), |copied| {
                    let (first, failed) = copied.unwrap_or_else(|| (None, vec!["errore imprevisto".to_owned()]));
                    Message::Copied(first, failed)
                });
            }
            Message::Copied(first_pth, failed) => {
                self.copying = false;
                self.add_error = if failed.is_empty() {
                    String::new()
                } else {
                    format!("Non sono riuscito a copiare nella cartella delle voci: {}.", failed.join(", "))
                };
                self.relist();
                if let Some(v) = first_pth {
                    self.choose_voice(Some(v));
                }
                self.apply_model();
            }
            Message::AddBeatrice => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("Aggiungi una voce Beatrice (la sua cartella)")
                            .pick_folder()
                            .await
                            .map(|f| f.path().to_owned())
                    },
                    Message::BeatricePicked,
                );
            }
            Message::BeatricePicked(None) => return Task::none(),
            Message::BeatricePicked(Some(path)) => {
                if self.copying {
                    return Task::none();
                }
                if !beatrice::is_voice(&path) {
                    self.add_error = "Questa cartella non è una voce Beatrice: dentro devono esserci model_info.json e converter.onnx.".to_owned();
                    return Task::none();
                }
                self.copying = true;
                self.add_error.clear();
                return Task::perform(off_thread(move || copy_beatrice(path)), |copied| {
                    Message::BeatriceCopied(copied.unwrap_or_else(|| Err("Non sono riuscito a copiare la voce Beatrice: errore imprevisto.".to_owned())))
                });
            }
            Message::BeatriceCopied(Err(why)) => {
                self.copying = false;
                self.add_error = why;
                return Task::none();
            }
            Message::BeatriceCopied(Ok(target)) => {
                self.copying = false;
                self.add_error.clear();
                self.relist();
                self.choose_voice(Some(target));
                self.apply_model();
            }
            Message::PickIndex => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("Scegli l'index della voce")
                            .add_filter("Index RVC", &["index"])
                            .pick_file()
                            .await
                            .map(|f| f.path().to_owned())
                    },
                    Message::IndexPicked,
                );
            }
            Message::IndexPicked(Some(path)) => {
                self.saved.own.index = Some(path.to_string_lossy().into_owned());
                self.apply_model();
            }
            Message::IndexPicked(None) => return Task::none(),
            Message::NoIndex => {
                self.saved.own.index = Some(String::new());
                self.apply_model();
            }
            Message::AutoIndex => {
                self.saved.own.index = None;
                self.apply_model();
            }
            Message::OpenFolder => {
                let dir = voices_dir();
                let _ = std::fs::create_dir_all(&dir);
                #[cfg(windows)]
                let _ = std::process::Command::new("explorer").arg(&dir).spawn();
                #[cfg(not(windows))]
                let _ = std::process::Command::new("xdg-open").arg(&dir).spawn();
                return Task::none();
            }
            Message::Refresh => {
                self.open = None;
                self.relist();
                let devices = list_devices();
                self.keep_voice();
                // Also for the same voice: its index may have come or gone.
                self.apply_model();
                self.save();
                return devices;
            }
            Message::Tick => {
                if engine::LEVEL_DB.load(Ordering::Relaxed) > -60 {
                    self.mic_seen = true;
                }
                let live = engine::ON.load(Ordering::SeqCst) && engine::state() == engine::State::Ready;
                let total = engine::GAPS.load(Ordering::Relaxed) + engine::DROPS.load(Ordering::Relaxed);
                self.dropouts.update(live.then(|| (self.saved.voice.clone(), self.saved.block)), total, Instant::now());
                let job = addestra::snapshot();
                if job.finished != self.seen_finished {
                    self.seen_finished = job.finished;
                    self.env = env_state();
                    let index_lost = self.relist();
                    if index_lost || (!job.failed && !self.last_setup) {
                        // A new index beside the voice in use (an index
                        // only job, say) is taken up; the same as now
                        // changes nothing.
                        self.apply_model();
                    }
                    if let Some(made) = job.voice.filter(|_| !job.failed && !self.last_setup) {
                        // Trained with a new index: that one, not the one
                        // chosen by hand for the old voice.
                        if let Some(own) = self.saved.per_voice.get_mut(&made) {
                            own.index = None;
                        }
                        // The voice just trained: chosen if none was, or
                        // loaded again if it's the one in use (its file
                        // changed); any other voice in use is left alone.
                        if self.saved.voice.is_none() {
                            self.choose_voice(Some(made));
                            self.apply_model();
                        } else if self.saved.voice.as_deref() == Some(made.as_str()) {
                            self.saved.own.index = None;
                            self.apply_model();
                            engine::reload_model();
                        }
                    }
                    self.save();
                }
                // The shortcut may have switched it.
                let on = engine::ON.load(Ordering::SeqCst);
                if on == self.saved.on {
                    return Task::none();
                }
                self.saved.on = on;
            }
        }
        self.save();
        Task::none()
    }

    fn batch(&self) -> u32 {
        if self.saved.train_engine == 1 {
            match self.saved.train_batch_bea {
                0 => beatrice_batch(self.gpu.as_ref().map(|g| g.1)),
                b => b.min(16),
            }
        } else {
            match self.saved.train_batch {
                0 => self.gpu.as_ref().map_or(4, |g| addestra::batch_for(g.1)),
                b => b.min(32),
            }
        }
    }

    fn job(&self, train: bool) -> Option<addestra::Job> {
        let s = &self.saved;
        Some(addestra::Job {
            name: s.train_name.trim().to_owned(),
            dataset: PathBuf::from(s.train_dir.as_ref()?),
            version_two: !s.train_v1,
            sr: s.train_sr,
            epochs: s.train_epochs.max(1),
            batch: self.batch(),
            save_every: s.train_save_every.max(1),
            train,
            fresh: s.train_fresh,
            mode: s.train_mode.min(2),
            base: s.train_base.min(addestra::BASES.len() - 1),
            auto_stop: s.train_auto,
            beatrice: s.train_engine == 1,
            steps: s.train_steps.clamp(1000, 30_000),
        })
        .filter(|j| !j.name.is_empty())
    }

    fn update_training(&mut self, message: Message) -> Task<Message> {
        let s = &mut self.saved;
        match message {
            Message::Tab(i) => {
                s.tab = i.min(1) as u8;
                self.open = None;
            }
            // Not while a job runs: its name and engine pick where it saves.
            // A folder picked meanwhile is kept: the job has its own copy.
            Message::TrainName(_) | Message::PickDataset | Message::TrainEngine(_)
                if addestra::snapshot().busy =>
            {
                return Task::none();
            }
            Message::TrainName(name) => s.train_name = name.chars().take(60).collect(),
            Message::PickDataset => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("La cartella con le registrazioni della voce")
                            .pick_folder()
                            .await
                            .map(|f| f.path().to_owned())
                    },
                    Message::DatasetPicked,
                );
            }
            Message::DatasetPicked(Some(dir)) => {
                if s.train_name.trim().is_empty() {
                    s.train_name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                }
                let dir = dir.to_string_lossy().into_owned();
                self.saved.train_dir = Some(dir.clone());
                self.save();
                return self.count_dataset(dir);
            }
            Message::DatasetPicked(None) => return Task::none(),
            Message::TrainVersion(i) => s.train_v1 = i == 1,
            Message::TrainRate(i) => s.train_sr = [32_000, 40_000, 48_000][i.min(2)],
            Message::TrainSet(knob, v) => match knob {
                TrainKnob::Epochs => s.train_epochs = (v / 10 * 10).clamp(10, 1000),
                // 0: automatic, as the card's memory suggests.
                TrainKnob::Batch if s.train_engine == 1 => s.train_batch_bea = v.min(16),
                TrainKnob::Batch => s.train_batch = v.min(32),
                TrainKnob::SaveEvery => s.train_save_every = (v / 5 * 5).clamp(5, 100),
            TrainKnob::Steps => s.train_steps = (v * 500).clamp(1000, 30_000),
            },
            Message::TrainFresh(on) => s.train_fresh = on,
            Message::TrainBase(i) => s.train_base = i.min(addestra::BASES.len() - 1),
            Message::TrainAuto(on) => s.train_auto = on,
            Message::TrainEngine(i) => s.train_engine = i.min(1) as u8,
            Message::SetupBeatrice => {
                if addestra::start_setup_beatrice() {
                    self.last_setup = true;
                    // The setup starts by undoing the old one.
                    self.env.2 = false;
                }
            }
            Message::Setup => {
                if addestra::start_setup() {
                    self.last_setup = true;
                    self.env.0 = false;
                }
            }
            Message::Train(model) => {
                if let Some(job) = self.job(model) {
                    if addestra::start(job) {
                        self.last_setup = false;
                        self.last_index_only = !model;
                        // Once only: the next start resumes from where this
                        // one gets to.
                        self.saved.train_fresh = false;
                    }
                }
            }
            Message::StopTrain => addestra::stop(),
            Message::TrainMode(i) => {
                s.train_mode = i.min(2) as u8;
                addestra::set_mode(s.train_mode);
            }
            Message::Pause(on) => {
                addestra::pause(on);
                return Task::none();
            }
            Message::OpenPath(path) => {
                // What isn't there yet (no training saved so far) opens the
                // nearest folder that is, without making any.
                let path = path.ancestors().find(|p| p.exists()).map(std::path::Path::to_path_buf).unwrap_or(path);
                #[cfg(windows)]
                let _ = std::process::Command::new("explorer").arg(&path).spawn();
                #[cfg(not(windows))]
                let _ = std::process::Command::new("xdg-open").arg(&path).spawn();
                return Task::none();
            }
            _ => return Task::none(),
        }
        self.save();
        Task::none()
    }

    fn training_view<'a>(&'a self, look: Look<'a>) -> (Element<'a, Message>, Element<'a, Message>, Element<'a, Message>) {
        let (theme, window) = (look.theme, look.window);
        let s = &self.saved;
        let job = addestra::snapshot();
        let ready = self.env.0;
        let label = |words: &'static str| -> Element<'_, Message> { text(words).size(14).color(theme.secondary).into() };
        let free = !job.busy;
        let bea_engine = s.train_engine == 1;
        let card = match &self.gpu {
            Some((name, memory)) => format!("Scheda video: {name}, {:.0} GB.", *memory as f32 / 1024.0),
            None => "Nessuna scheda NVIDIA: PyTorch userebbe il processore, decine di volte più lento.".to_owned(),
        };
        let env_ready = if bea_engine { self.env.2 } else { ready };
        let setup = if bea_engine { Message::SetupBeatrice } else { Message::Setup };
        let environment: Element<'_, Message> = if env_ready {
            column![
                section(theme, "1 · Preparazione: fatta"),
                hint(
                    theme,
                    if bea_engine {
                        format!("Beatrice pronto: {}.", self.env.3)
                    } else {
                        format!("Ambiente pronto: {}. {card}", self.env.1)
                    }
                ),
                row![
                    action(theme, if bea_engine { "Reinstalla Beatrice" } else { "Reinstalla l'ambiente" }, Kind::Plain, free.then_some(setup)).small(),
                    action(theme, "Apri cartella addestramento", Kind::Plain, Some(Message::OpenPath(addestra::root()))).small(),
                ]
                .spacing(8),
            ]
            .spacing(8)
            .into()
        } else {
            wet(
                theme,
                &self.dried[6],
                column![
                    section(theme, "1 · Preparazione (una volta sola)"),
                    text("Prima di addestrare va preparato l'ambiente").size(17).color(theme.text),
                    hint(
                        theme,
                        if bea_engine {
                            "Beatrice ha un ambiente suo: Python, PyTorch 2.8 e l'addestratore ufficiale, circa 4 GB nella cartella dei dati di Cambiavoce. Si fa una volta sola.".to_owned()
                        } else {
                            format!("Scarica Python e PyTorch (circa 3 GB) nella cartella dei dati di Cambiavoce, una volta sola. Serve solo per addestrare; l'index si crea anche senza. {card}")
                        }
                    ),
                    action(theme, if bea_engine { "Prepara Beatrice" } else { "Prepara l'ambiente" }, Kind::Primary, free.then_some(setup)),
                ]
                .spacing(10),
            )
        };
        let dataset = s.train_dir.clone().unwrap_or_default();
        let data = column![
            section(theme, "2 · La voce da imparare"),
            label("Nome della voce"),
            {
                let name = form::entry(theme, "nome-voce", "es. Mario", &s.train_name);
                if free { name.on_input(Message::TrainName) } else { name }
            },
            label("Cartella con le registrazioni"),
            row![
                form::readout(theme, dataset, "Nessuna cartella scelta", false).width(Length::Fill),
                action(theme, "Scegli cartella…", Kind::Plain, free.then_some(Message::PickDataset)),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
            hint(
                theme,
                if self.dataset_info.is_empty() {
                    "Solo la voce da imitare, senza musica, rumori o altre persone: wav, mp3, flac, ogg o m4a, anche in sottocartelle. Bastano 10-30 minuti di parlato pulito; più è vario (toni, emozioni, volume), meglio imita.".to_owned()
                } else {
                    format!("{} Solo la voce da imitare, senza musica né altre persone; meglio 10-30 minuti di parlato pulito.", self.dataset_info)
                }
            ),
        ]
        .spacing(8);
        let rate = match s.train_sr {
            32_000 => 0,
            48_000 => 2,
            _ => 1,
        };
        let batch = self.batch();
        let suggested = self.gpu.as_ref().map_or(4, |g| addestra::batch_for(g.1));
        let base = s.train_base.min(addestra::BASES.len() - 1);
        let base_ok = addestra::base_available(base, !s.train_v1, s.train_sr);
        let base_note = if base_ok {
            format!("{} La prima volta li scarica (circa 1,3 GB, tranne RVC ufficiale).", addestra::BASES[base].1)
        } else {
            format!("{} non esiste per {}: si parte da RVC ufficiale.", addestra::BASES[base].0, if s.train_v1 { "RVC v1" } else { "questa frequenza" })
        };
        let epochs_note = if self.dataset_minutes > 0.0 {
            let guess = addestra::epochs_guess(self.dataset_minutes, if base_ok { base } else { 0 });
            format!(
                "Per {:.0} minuti di registrazioni ne servono circa {guess}{}",
                self.dataset_minutes.max(1.0),
                if s.train_auto { "; si ferma da solo al momento giusto, quindi qui basta un tetto largo (per esempio 500)." } else { ". Troppe e impara anche i difetti." }
            )
        } else {
            "Scegli la cartella delle registrazioni per avere una stima.".to_owned()
        };
        let bea = s.train_engine == 1;
        let adv = s.train_advanced;
        let mut rows: Vec<Element<'_, Message>> = vec![
            section(theme, "3 · Impostazioni"),
            hint(
                theme,
                if free {
                    "Quelle già scelte vanno bene quasi sempre: se è la prima volta, lasciale così."
                } else {
                    "Ora valgono per il prossimo addestramento, non per quello in corso (tranne «Mentre addestra, il PC…»)."
                },
            ),
            label("Motore"),
            if free {
                choices(theme, &["RVC", "Beatrice"], usize::from(bea), Message::TrainEngine)
            } else {
                form::readout(theme, if bea { "Beatrice" } else { "RVC" }.to_owned(), "", false).into()
            },
            hint(
                theme,
                if bea {
                    "Beatrice: voce un po' meno fedele, ma dal vivo gira sul processore e lascia libera la scheda video (utile mentre giochi). Ritardo proprio di circa 30 ms."
                } else {
                    "RVC: la voce più fedele. Dal vivo usa la scheda video. Consigliato se non sai cosa scegliere."
                },
            ),
        ];
        if bea {
            rows.push(
                slider("Passi", s.train_steps / 500, 60, |v| Message::TrainSet(TrainKnob::Steps, v))
                    .step(1)
                    .mark(false)
                    .shown(format!("{}", s.train_steps))
                    .view(theme),
            );
            rows.push(hint(theme, "Beatrice si addestra a passi invece che a epoche: 10 000 è il valore consigliato; con meno di 5 minuti di voce ne bastano 4000-6000."));
            if adv {
                rows.push(
                    slider("Batch", s.train_batch_bea.min(16), 16, |v| Message::TrainSet(TrainKnob::Batch, v))
                        .step(1)
                        .mark(false)
                        .shown(if s.train_batch_bea == 0 { format!("automatico ({batch})") } else { format!("{batch}") })
                        .view(theme),
                );
                rows.push(hint(theme, "Pezzi di voce per passo: 8 usa circa 9 GB della scheda video, 4 circa la metà. Tutto a sinistra: automatico."));
            }
        } else {
            rows.push(
                slider(if s.train_auto { "Epoche (al massimo)" } else { "Epoche" }, s.train_epochs, 1000, |v| Message::TrainSet(TrainKnob::Epochs, v))
                    .step(10)
                    .mark(false)
                    .shown(format!("{}", s.train_epochs))
                    .view(theme),
            );
            rows.push(hint(theme, epochs_note));
            rows.push(
                switch("Fermati da solo al momento giusto", s.train_auto, Some(Message::TrainAuto(!s.train_auto)))
                    .description("Consigliato. Ogni tanto prova a rifare dei pezzi di voce che non ha usato per imparare: quando smette di migliorare si ferma e tiene il risultato migliore, non l'ultimo. Così non impara a memoria i difetti.")
                    .view(look),
            );
            if adv {
                rows.extend([
                    label("Versione"),
                    choices(theme, &["RVC v2 (consigliata)", "RVC v1"], usize::from(s.train_v1), Message::TrainVersion),
                    label("Frequenza del modello"),
                    choices(theme, &["32 kHz", "40 kHz", "48 kHz"], rate, Message::TrainRate),
                    hint(theme, "40 kHz va bene quasi sempre; 48 kHz solo con registrazioni di alta qualità."),
                    label("Modello di partenza"),
                    choices(theme, &addestra::BASES.map(|b| b.0), base, Message::TrainBase),
                    hint(theme, base_note),
                    slider("Batch", s.train_batch.min(32), 32, |v| Message::TrainSet(TrainKnob::Batch, v))
                        .step(1)
                        .mark(false)
                        .shown(if s.train_batch == 0 { format!("automatico ({batch})") } else { format!("{batch} (consigliato {suggested})") })
                        .view(theme),
                    hint(theme, "Pezzi di voce per passo: più alto è più veloce ma usa più memoria della scheda video. Se la memoria finisce, si dimezza da solo. Tutto a sinistra: automatico."),
                    slider("Salva ogni", s.train_save_every, 100, |v| Message::TrainSet(TrainKnob::SaveEvery, v))
                        .step(5)
                        .mark(false)
                        .shown(format!("{} epoche", s.train_save_every))
                        .view(theme),
                ]);
            }
        }
        rows.extend([
            form::rule(theme),
            label("Mentre addestra, il PC…"),
            choices(theme, &["Al massimo", "Bilanciato", "Leggero"], usize::from(s.train_mode.min(2)), Message::TrainMode),
            hint(
                theme,
                match s.train_mode.min(2) {
                    0 => "Usa tutta la scheda video: il più veloce, ma intanto il PC rallenta.",
                    1 => "Quasi alla stessa velocità, lasciando un po' di respiro al PC.",
                    _ => "Circa due volte più lento, ma puoi giocare o usare il cambiavoce dal vivo come se non addestrasse.",
                },
            ),
            hint(theme, "Si può cambiare anche mentre addestra."),
        ]);
        if adv {
            rows.push(
                switch("Riparti da zero", s.train_fresh, Some(Message::TrainFresh(!s.train_fresh)))
                    .description("Spento: se questa voce era già in addestramento, riprende da dove era arrivata. Acceso: ricomincia dall'inizio.")
                    .view(look),
            );
        }
        rows.push(form::rule(theme));
        rows.push(
            switch("Mostra impostazioni avanzate", adv, Some(Message::TrainAdvanced(!adv)))
                .description("Versione, frequenza, modello di partenza, batch e salvataggi: per chi sa già cosa sono.")
                .view(look),
        );
        let settings = form::group(rows);

        let can = free && self.job(true).is_some();
        let mut progress: Vec<Element<'_, Message>> = Vec::new();
        if let Some(guard) = addestra::gpu_guard() {
            progress.push(boxed(theme, text(guard).size(14).font(fonts::BOLD).color(theme.text).width(Length::Fill)));
        }
        if !job.busy && !job.failed && job.what == "Finito" {
            if let Some(made) = job.voice.clone() {
                let shown = made.trim_end_matches(".pth").trim_end_matches(".beatrice").to_owned();
                progress.push(boxed(
                    theme,
                    column![
                        text(format!("La voce «{shown}» è pronta")).size(18).color(theme.text),
                        hint(theme, "La trovi nell'elenco della scheda «Dal vivo»: sceglila, accendi il cambiavoce e prova."),
                        action(theme, "Usala subito", Kind::Primary, Some(Message::UseVoice(made))),
                    ]
                    .spacing(8),
                ));
            }
        }
        if job.failed {
            progress.push(boxed(
                theme,
                column![
                    text("Non è andato a buon fine").size(18).color(theme.danger_text),
                    hint(theme, job.detail.clone()),
                    hint(
                        theme,
                        // Only where there is something to resume from.
                        if self.last_setup || self.last_index_only || s.train_fresh {
                            "Nel registro qui sotto c'è il dettaglio. Puoi riprovare."
                        } else if !bea && !["G_latest.pth", "G_prima.pth"].iter().any(|f| addestra::experiment(&s.train_name).join(f).exists()) {
                            "Nel registro qui sotto c'è il dettaglio. Puoi riprovare: non c'era ancora niente di salvato, quindi ricomincia dall'inizio."
                        } else {
                            "Nel registro qui sotto c'è il dettaglio. Puoi riprovare: riprende da dove era."
                        }
                    ),
                ]
                .spacing(6),
            ));
        }
        if job.what.is_empty() && job.log.is_empty() {
            progress.push(hint(theme, "Qui vedrai cosa sta facendo, quanto manca e il registro. Puoi usare il PC mentre addestra: a destra scegli quanto deve pesare."));
        }
        if let Some((guess, at)) = job.estimate {
            progress.push(
                text(format!(
                    "Epoche giuste stimate: circa {guess} (calcolata sui progressi fino all'epoca {at}{})",
                    job.best.map_or(String::new(), |b| format!("; la migliore finora è l'epoca {b}"))
                ))
                .size(14)
                .font(fonts::BOLD)
                .color(theme.text)
                .into(),
            );
        }
        if !job.what.is_empty() && job.busy {
            progress.push(text(job.what.clone()).size(22).color(LIVE).into());
            if let Some(p) = job.progress {
                progress.push(bar(theme, p));
            }
            if !job.detail.is_empty() {
                progress.push(hint(theme, job.detail.clone()));
            }
        }
        // The heart is beside what it's doing; the log, when there's one, takes
        // the room.
        let used = if job.log.is_empty() { if env_ready { 560.0 } else { 660.0 } } else { window.height };
        let mut progress = vec![
            section(theme, "Avanzamento"),
            row![heart(&self.heart, window, if self.guide { window.height } else { used }), form::group(progress)]
                .spacing(18)
                .align_y(Alignment::Center)
                .into(),
        ];
        if !job.log.is_empty() {
            let lines = job.log.iter().rev().take(18).rev().fold(column![].spacing(2), |c, line| {
                c.push(text(line.clone()).size(12).color(theme.muted))
            });
            progress.push(label("Registro dettagliato"));
            progress.push(boxed(theme, lines));
        }
        let name = addestra::safe(&s.train_name);
        let saves = if bea { addestra::experiment(&format!("{name}-beatrice")).join("uscita") } else { addestra::experiment(&name).join("pesi") };
        progress.push(
            row![
                action(theme, "Apri i salvataggi", Kind::Plain, Some(Message::OpenPath(saves))).small(),
                action(theme, "Apri il registro", Kind::Plain, Some(Message::OpenPath(addestra::root().join("registro.txt")))).small(),
            ]
            .spacing(8)
            .into(),
        );
        let main = column![environment, form::rule(theme), data, form::rule(theme), form::group(progress)].spacing(18);
        let bottom: Element<'_, Message> = if job.busy {
            column![
                row![
                    action(
                        theme,
                        if job.paused { "Riprendi" } else { "Pausa" },
                        Kind::Plain,
                        (job.what != "Preparo gli audio").then_some(Message::Pause(!job.paused)),
                    )
                    .wide(42.0),
                    action(theme, "Ferma", Kind::Danger, Some(Message::StopTrain)).wide(42.0),
                ]
                .spacing(8),
                hint(theme, "Ferma salva il punto raggiunto: la prossima volta riprende da lì."),
            ]
            .spacing(8)
            .into()
        } else {
            let why = if !env_ready {
                "Prima prepara l'ambiente (a sinistra, in alto)."
            } else if !can {
                "Scrivi un nome e scegli la cartella con le registrazioni."
            } else if bea {
                "Taglia gli audio, addestra e alla fine la voce compare nell'elenco «Dal vivo»."
            } else {
                "Prepara gli audio, crea l'index e addestra: voce e index finiscono nell'elenco «Dal vivo»."
            };
            let mut parts: Vec<Element<'_, Message>> = vec![
                section(theme, "4 · Avvia"),
                hint(theme, why),
                action(
                    theme,
                    if bea { "Addestra la voce (Beatrice)" } else { "Addestra la voce" },
                    Kind::Primary,
                    (can && env_ready).then_some(Message::Train(true)),
                )
                .wide(42.0)
                .into(),
            ];
            if !bea {
                parts.push(action(theme, "Crea solo l'index", Kind::Plain, can.then_some(Message::Train(false))).wide(32.0).into());
            }
            column(parts).spacing(8).into()
        };
        (main.into(), settings, bottom)
    }

    fn subscription(&self) -> Subscription<Message> {
        iced::time::every(Duration::from_millis(250)).filter_map(|_| news().then_some(Message::Tick))
    }

    fn live_view<'a>(&'a self, look: Look<'a>) -> (Element<'a, Message>, Element<'a, Message>, Element<'a, Message>) {
        let (theme, window) = (look.theme, look.window);
        let s = &self.saved;
        let dropdown = |drop: Drop, options: Vec<String>, current: Option<usize>| {
            let shown = options.clone();
            form::dropdown(
                options,
                current,
                self.open == Some(drop),
                Message::Toggle(drop),
                move |i| Message::Pick(drop, i, shown.get(i).cloned().unwrap_or_default()),
            )
            .view(look)
        };
        let label = |words: &'static str| -> Element<'_, Message> { text(words).size(14).color(theme.secondary).into() };
        let hotkey_name = hotkey::NAMES[usize::from(s.hotkey).min(hotkey::NAMES.len() - 1)];
        let (headline, detail) = match engine::state() {
            engine::State::NoModel => ("Nessuna voce scelta".to_owned(), "Scegli una voce dall'elenco qui sopra, o aggiungine una. Intanto Discord sente silenzio.".to_owned()),
            engine::State::Loading => ("Carico la voce…".to_owned(), "Qualche secondo.".to_owned()),
            engine::State::Failed => (
                "Non parte".to_owned(),
                format!("{} Prova un'altra voce, o controlla il microfono a destra. Intanto Discord sente silenzio.", engine::text(&engine::ERROR)),
            ),
            engine::State::Ready if !s.on => (
                "Spento".to_owned(),
                format!("La voce è pronta, ma da spento Discord sente silenzio, nemmeno la tua voce vera. Per accendere il cambiavoce premi il pulsante in basso a destra, o {hotkey_name}."),
            ),
            engine::State::Ready => {
                let compute = engine::COMPUTE_MS.load(Ordering::Relaxed);
                let stages = engine::STAGES.lock().map(|s| *s).unwrap_or_default();
                let mut line = if s.advanced {
                    if s.voice.as_ref().is_some_and(|v| v.to_lowercase().ends_with(".beatrice")) {
                        // Beatrice has none of RVC's stages.
                        format!(
                            "Ritardo circa {} ms: calcolo {} ms per blocco da {} ms. {}",
                            engine::LATENCY_MS.load(Ordering::Relaxed),
                            compute,
                            s.block,
                            engine::text(&engine::ERROR)
                        )
                    } else {
                    format!(
                        "Ritardo circa {} ms: calcolo {} ms per blocco da {} ms (HuBERT {:.0}, index {:.1}, intonazione {:.0}, sintesi {:.0}). {}",
                        engine::LATENCY_MS.load(Ordering::Relaxed),
                        compute,
                        s.block,
                        stages[0],
                        stages[1],
                        stages[2],
                        stages[3],
                        engine::text(&engine::ERROR)
                    )
                    }
                } else {
                    format!(
                        "Parla: la voce cambiata esce con circa {} ms di ritardo.",
                        engine::LATENCY_MS.load(Ordering::Relaxed)
                    )
                };
                if compute >= u32::from(s.block) {
                    line.push_str(if s.block < 160 {
                        " Il computer non sta al passo (la voce va a scatti): a destra, in «Ritardo», scegli «Pulito»."
                    } else {
                        " Il computer non sta al passo (la voce va a scatti): prova a chiudere i programmi pesanti."
                    });
                }
                ("Acceso".to_owned(), line)
            }
        };
        let note = engine::text(&engine::NOTE);
        let voice_index = s.voice.as_ref().and_then(|v| self.voices.iter().position(|x| x == v));
        let bea_live = s.voice.as_ref().is_some_and(|v| v.to_lowercase().ends_with(".beatrice"));
        let mut list = column![].spacing(2);
        for (i, v) in self.voices.iter().enumerate() {
            let chosen = voice_index == Some(i);
            let (name, kind) = match v.strip_suffix(".beatrice") {
                Some(n) => (n.to_owned(), "Beatrice · sul processore"),
                None => (v.trim_end_matches(".pth").trim_end_matches(".PTH").to_owned(), "RVC"),
            };
            let (picked, lit, ink, quiet, lip) = (theme.active, theme.raised, theme.text, theme.muted, theme.accent);
            list = list.push(
                button(
                    row![
                        text(name).size(15).color(ink).width(Length::Fill),
                        text(kind).size(12).color(if chosen { ink } else { quiet }),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                )
                .width(Length::Fill)
                .padding(Padding { top: 8.0, bottom: 8.0, left: 12.0, right: 12.0 })
                .on_press(Message::Pick(Drop::Voice, i, v.clone()))
                .style(move |_, status| button::Style {
                    background: Some(
                        if chosen {
                            picked
                        } else if matches!(status, button::Status::Hovered | button::Status::Pressed) {
                            lit
                        } else {
                            Color::TRANSPARENT
                        }
                        .into(),
                    ),
                    text_color: ink,
                    border: Border { color: if chosen { lip } else { Color::TRANSPARENT }, width: 1.0, radius: 5.0.into() },
                    ..button::Style::default()
                }),
            );
        }
        let voices: Element<'_, Message> = if self.voices.is_empty() {
            wet(
                theme,
                &self.dried[3],
                column![
                    text("Nessuna voce, per ora").size(17).color(theme.text),
                    hint(theme, "Aggiungi un file .pth (con il suo .index, se c'è) con «Aggiungi voce…», oppure addestrane una nella scheda «Addestra una voce»."),
                ]
                .spacing(6)
                .align_x(Alignment::Center),
            )
        } else {
            wet(theme, &self.dried[3], list)
        };
        let index = self.index_path();
        // Once loaded, the engine's line on the voice says whether it took
        // the index.
        let index_rejected = !bea_live
            && index.is_some()
            && engine::state() == engine::State::Ready
            && engine::text(&engine::ERROR).contains("senza index");
        let index_line = if bea_live {
            "Voce Beatrice: gira sul processore, la scheda video resta libera.".to_owned()
        } else {
            let file = index.as_ref().map(|p| p.file_name().unwrap_or_default().to_string_lossy());
            index_words(s.own.index.as_deref(), file.as_deref(), s.own.index_rate, s.advanced, index_rejected)
        };
        let mut index_row = row![text(index_line).size(13).color(theme.secondary).width(Length::Fill)].spacing(6).align_y(Alignment::Center);
        if !bea_live && voice_index.is_some() && s.advanced {
            index_row = index_row
                .push(action(theme, "Scegli index…", Kind::Ghost, Some(Message::PickIndex)).small())
                .push(action(theme, "Automatico", Kind::Ghost, Some(Message::AutoIndex)).small())
                .push(action(theme, "Senza", Kind::Ghost, Some(Message::NoIndex)).small());
        }
        let level = engine::LEVEL_DB.load(Ordering::Relaxed);
        let ink = match engine::state() {
            engine::State::Failed => theme.danger_text,
            engine::State::Ready if s.on => LIVE,
            _ => theme.text,
        };
        let mut state = vec![text(headline).size(24).color(ink).into(), hint(theme, detail)];
        if s.advanced && s.on && engine::state() == engine::State::Ready {
            state.push(hint(theme, self.dropouts.words(Instant::now())));
        }
        if let Some(why) = engine::gpu_error() {
            let loading = engine::state() == engine::State::Loading;
            state.push(boxed(
                theme,
                column![
                    text("La scheda video non è in uso: la voce gira sul processore").size(15).font(fonts::BOLD).color(theme.text).width(Length::Fill),
                    hint(theme, format!("Motivo: {}. Così può andare a scatti.", why.trim_end_matches('.'))),
                    action(theme, "Riprova la scheda video", Kind::Primary, (!loading).then_some(Message::RetryGpu)).small(),
                ]
                .spacing(8),
            ));
        }
        if s.output.is_none() {
            let words = if s.monitor {
                "Non hai scelto dove mandare la voce: la senti solo tu in cuffia. Per Discord scegli il cavo virtuale a destra, in «Dove va la voce»."
            } else {
                "Non hai scelto un'uscita, quindi la voce non va da nessuna parte: scegli dove mandarla a destra, in «Dove va la voce» (per Discord, il cavo virtuale)."
            };
            state.push(text(words).size(13).font(fonts::BOLD).color(theme.text).width(Length::Fill).into());
        }
        if self.copying {
            state.push(hint(theme, "Copio la voce nella cartella delle voci…"));
        }
        if !self.add_error.is_empty() {
            state.push(text(self.add_error.clone()).size(13).font(fonts::BOLD).color(theme.danger_text).width(Length::Fill).into());
        }
        if !note.is_empty() {
            state.push(text(note).size(13).font(fonts::BOLD).color(theme.danger_text).width(Length::Fill).into());
        }
        state.push(
            row![
                text("Microfono").size(13).color(theme.secondary),
                container(bar(theme, (level as f32 + 60.0) / 60.0)).width(Length::Fill),
                text(format!("{level} dB")).size(13).color(theme.secondary).width(54).align_x(Alignment::End),
            ]
            .spacing(10)
            .align_y(Alignment::Center)
            .into(),
        );
        if level < -70 {
            state.push(hint(theme, "Parla: la barra del microfono deve muoversi. Se resta ferma, a destra scegli un altro microfono."));
        }
        // It beats with the voice, beside its state. The page's other parts:
        // the header, the titles and buttons, then the voices.
        let list = if self.voices.is_empty() { 74.0 } else { 26.0 + 37.0 * self.voices.len() as f32 };
        let crowded = self.guide || (!s.first_run_done && (self.first_run || s.output.is_none()));
        let state = column![
            section(theme, "Stato"),
            row![heart(&self.heart, window, if crowded { window.height } else { 300.0 + list }), form::group(state)]
                .spacing(18)
                .align_y(Alignment::Center),
        ]
        .spacing(8);
        let mut top: Vec<Element<'_, Message>> = Vec::new();
        if !s.first_run_done && (self.first_run || s.output.is_none()) {
            let line = |state: &'static str, ink: Color, title: &'static str| -> Element<'_, Message> {
                // The UI font has no check marks: a word on the right.
                row![
                    text(title).size(14).color(theme.text).width(Length::Fill),
                    text(state).size(13).font(fonts::BOLD).color(ink),
                ]
                .spacing(6)
                .align_y(Alignment::Center)
                .into()
            };
            let check = |ok: bool, title: &'static str| if ok { line("fatto", theme.text, title) } else { line("da fare", theme.muted, title) };
            // The cable chosen, whichever it is, before the first one found.
            let cable = self
                .outputs
                .iter()
                .find(|o| s.output.as_ref() == Some(*o) && is_cable(o))
                .or_else(|| virtual_cable(&self.outputs));
            let cable_on = cable.is_some_and(|c| s.output.as_ref() == Some(c));
            let mut parts: Vec<Element<'_, Message>> = vec![
                row![
                    text("Prima configurazione").size(18).color(theme.text).width(Length::Fill),
                    action(theme, "Fatto, nascondi", Kind::Plain, Some(Message::FirstRunDone)).small(),
                ]
                .align_y(Alignment::Center)
                .into(),
            ];
            if self.mic_seen && s.output.is_some() {
                parts.push(text("Tutto pronto: il microfono si sente e la voce ha un'uscita.").size(13).font(fonts::BOLD).color(theme.text).width(Length::Fill).into());
            }
            parts.push(check(self.mic_seen, "Microfono"));
            parts.push(hint(
                theme,
                if self.mic_seen {
                    "Ti sento: la barra del microfono si muove."
                } else {
                    "Parla: la barra del microfono in «Stato» deve muoversi. Se resta ferma, a destra scegli un altro microfono."
                },
            ));
            parts.push(check(cable_on, "Cavo virtuale"));
            match cable {
                Some(name) if cable_on => parts.push(hint(theme, format!("La voce va in «{name}»."))),
                Some(name) => {
                    parts.push(hint(theme, format!("Trovato «{name}»: sceglilo come uscita della voce.")));
                    let i = self.outputs.iter().position(|o| o == name).unwrap_or(0);
                    parts.push(action(theme, format!("Usa «{name}»"), Kind::Primary, Some(Message::Pick(Drop::Output, i + 2, name.clone()))).small().into());
                }
                None => {
                    parts.push(hint(theme, "Per usare la voce in Discord serve un cavo virtuale: VB-CABLE è gratuito. Dopo averlo installato premi «Aggiorna»."));
                    parts.push(
                        action(theme, "Scarica VB-CABLE", Kind::Primary, Some(Message::OpenUrl("https://vb-audio.com/Cable/".to_owned()))).small().into(),
                    );
                }
            }
            // Discord can't be seen from here: never "fatto".
            parts.push(line("da controllare", theme.muted, "In Discord"));
            parts.push(hint(
                theme,
                format!(
                    "In Discord apri Impostazioni › Voce e video › Dispositivo di ingresso. {}",
                    discord_hint(s.output.as_deref(), &self.outputs, &self.inputs)
                ),
            ));
            top.push(wet(theme, &self.dried[6], column(parts).spacing(6)));
        }
        let adding = row![
            action(theme, "Aggiungi voce…", Kind::Plain, (!self.copying).then_some(Message::AddVoice)).small(),
            action(theme, "Aggiungi voce Beatrice…", Kind::Plain, (!self.copying).then_some(Message::AddBeatrice)).small(),
            action(theme, "Apri cartella voci", Kind::Plain, Some(Message::OpenFolder)).small(),
        ]
        .spacing(8)
        .align_y(Alignment::Center);
        let again = action(theme, "Aggiorna", Kind::Ghost, Some(Message::Refresh)).small();
        // In a narrow window they go on a second line.
        let buttons: Element<'_, Message> = if window.width < 980.0 {
            adding.push(again).wrap().into()
        } else {
            adding.push(Space::new().width(Length::Fill)).push(again).into()
        };
        let main = column(top).push(column![
            section(theme, "1 · Scegli la voce"),
            buttons,
            voices,
        ]
        .push(voice_index.map(|_| index_row))
        .push(form::rule(theme))
        .push(state)
        .spacing(14))
        .spacing(14);
        // A device chosen before and not found now is shown as such, last,
        // not as the default: the engine doesn't send the voice there.
        let missing = |list: &Vec<String>, chosen: &Option<String>| {
            chosen.as_ref().filter(|c| c.as_str() != "*" && !list.contains(c)).map(|c| {
                if self.devices_listed { format!("«{c}» (non trovato)") } else { c.clone() }
            })
        };
        let device_options = |list: &Vec<String>, chosen: &Option<String>| {
            std::iter::once("Predefinito di sistema".to_owned()).chain(list.iter().cloned()).chain(missing(list, chosen)).collect::<Vec<_>>()
        };
        let device_index = |list: &Vec<String>, chosen: &Option<String>| {
            Some(match chosen {
                None => 0,
                Some(c) => list.iter().position(|x| x == c).map_or(list.len() + 1, |i| i + 1),
            })
        };
        let devices = form::group([
            section(theme, "2 · Microfono e uscita"),
            label("Microfono"),
            dropdown(Drop::Input, device_options(&self.inputs, &s.input), device_index(&self.inputs, &s.input)),
            label("Dove va la voce (per Discord: un cavo virtuale)"),
            dropdown(
                Drop::Output,
                ["Nessuna uscita (solo ascolto)".to_owned(), "Predefinito di sistema".to_owned()]
                    .into_iter()
                    .chain(self.outputs.iter().cloned())
                    .chain(missing(&self.outputs, &s.output))
                    .collect(),
                Some(match s.output.as_deref() {
                    None => 0,
                    Some("*") => 1,
                    Some(name) => self.outputs.iter().position(|x| x == name).map_or(self.outputs.len() + 2, |i| i + 2),
                }),
            ),
            label("Cuffie per ascoltarti"),
            dropdown(Drop::Monitor, device_options(&self.outputs, &s.monitor_device), device_index(&self.outputs, &s.monitor_device)),
            hint(theme, discord_hint(s.output.as_deref(), &self.outputs, &self.inputs)),
        ]);
        let mode = MODES.iter().position(|&m| m == s.block).unwrap_or(usize::MAX);
        let delay = form::group([
            section(theme, "Ritardo"),
            choices_within(theme, &MODE_NAMES, mode, 344.0, Message::Mode),
            hint(
                theme,
                if bea_live {
                    // Beatrice runs on the processor.
                    "Veloce: risponde subito ma può gracchiare. Nitido: una via di mezzo, con meno ritardo di Pulito. Pulito: la voce migliore, con un attimo di ritardo. Se va a scatti, scegli Pulito."
                } else {
                    "Veloce: risponde subito ma può gracchiare. Nitido: suono pulito con meno ritardo di Pulito, ma fa lavorare di più la scheda video. Pulito: la voce migliore, con un attimo di ritardo. Se va a scatti, scegli Pulito."
                },
            ),
        ]);
        let delay_fine = form::group([
            slider("Blocco", u32::from(s.block), 300, |v| Message::Set(Knob::Block, v))
                .step(10)
                .mark(false)
                .shown(format!("{} ms", s.block))
                .on_release(Message::Released(Knob::Block))
                .view(theme),
        ]);
        let key_value = (i32::from(s.own.key) + 24) as u32;
        let gate_value = (i32::from(s.gate) + 90) as u32;
        let adv = s.advanced;
        let preset = match s.own.key {
            0 => 0,
            12 => 1,
            -12 => 2,
            _ => usize::MAX,
        };
        let speakers = if bea_live {
            let voice = s.voice.clone().unwrap_or_default();
            let mut cache = self.speakers.borrow_mut();
            if cache.0 != voice {
                *cache = (voice.clone(), crate::beatrice::speakers(&voices_dir().join(&voice)));
            }
            cache.1.clone()
        } else {
            Vec::new()
        };
        let mut knob_parts: Vec<Element<'_, Message>> = vec![section(theme, "Regolazioni")];
        if speakers.len() > 1 {
            let current = usize::try_from(s.own.speaker).unwrap_or(0).min(speakers.len() - 1);
            knob_parts.push(label("Voce del modello"));
            knob_parts.push(dropdown(Drop::Speaker, speakers, Some(current)));
            knob_parts.push(hint(theme, "Questo modello Beatrice contiene più voci: scegli quale usare."));
        }
        knob_parts.extend([
            label("Da che voce parti?"),
            choices_within(theme, &["Uguale", "Uomo → donna", "Donna → uomo"], preset, 340.0, |i| {
                Message::KeyPreset([0, 12, -12][i.min(2)])
            }),
            slider("Tonalità", key_value, 48, |v| Message::Set(Knob::Key, v))
                .step(1)
                .mark(false)
                .shown(format!("{:+} semitoni", s.own.key))
                .on_release(Message::Released(Knob::Key))
                .view(theme),
            hint(theme, "Se la voce esce troppo acuta o troppo grave, sposta la tonalità: 12 semitoni sono un'ottava."),
            slider("Somiglianza alla voce", u32::from(s.own.index_rate), 100, |v| Message::Set(Knob::Index, v))
                .step(5)
                .mark(false)
                .shown(format!("{}%", s.own.index_rate))
                .on_release(Message::Released(Knob::Index))
                .view(theme),
            hint(
                theme,
                if !bea_live && (index.is_none() || index_rejected) {
                    "Questa voce va senza index: qui non cambia niente finché non ne ha uno che funziona."
                } else {
                    "Più alta somiglia di più alla voce scelta; più bassa si capisce meglio quello che dici."
                },
            ),
        ]);
        if bea_live {
            knob_parts.push(
                slider("Formante", (i32::from(s.own.formant.clamp(-4, 4)) + 4) as u32, 8, |v| Message::Set(Knob::Formant, v))
                    .step(1)
                    .mark(false)
                    .shown(format!("{:+.1} semitoni", f32::from(s.own.formant.clamp(-4, 4)) / 2.0))
                    .on_release(Message::Released(Knob::Formant))
                    .view(theme),
            );
            knob_parts.push(hint(theme, "Più alto rende la voce più chiara, più basso più scura, senza cambiare la tonalità."));
        } else if adv {
            knob_parts.push(
                slider("Protezione consonanti", u32::from(s.own.protect), 50, |v| Message::Set(Knob::Protect, v))
                    .step(1)
                    .mark(false)
                    .shown(if s.own.protect >= 50 { "Spenta".to_owned() } else { format!("{}%", s.own.protect) })
                    .on_release(Message::Released(Knob::Protect))
                    .view(theme),
            );
            knob_parts.push(hint(theme, "Più bassa lascia le consonanti (S, T, respiri) più vicine alle tue: si capisce meglio, ma somiglia meno."));
        }
        knob_parts.extend([
            slider("Volume", u32::from(s.own.volume), 200, |v| Message::Set(Knob::Volume, v))
                .step(5)
                .mark(false)
                .shown(format!("{}%", s.own.volume))
                .on_release(Message::Released(Knob::Volume))
                .view(theme),
            slider("Segui il volume della voce", u32::from(s.own.loudness), 100, |v| Message::Set(Knob::Loudness, v))
                .step(5)
                .mark(false)
                .shown(format!("{}%", s.own.loudness))
                .on_release(Message::Released(Knob::Loudness))
                .view(theme),
            hint(theme, "Più alto: se parli piano esce piano, se urli esce forte. A 0% il volume lo decide la voce scelta."),
            slider("Taglia il rumore di fondo", gate_value, 70, |v| Message::Set(Knob::Gate, v))
                .step(1)
                .mark(false)
                .shown(if s.gate <= -90 { "Spento".to_owned() } else { format!("{} dB", s.gate) })
                .on_release(Message::Released(Knob::Gate))
                .view(theme),
            hint(theme, "Quando non parli la voce tace, così il fruscio e la tastiera non diventano parole. Se ti taglia l'inizio delle frasi, abbassalo verso sinistra."),
        ]);
        let knobs = form::group(knob_parts);
        let mut eq_parts: Vec<Element<'_, Message>> = vec![
            section(theme, "Equalizzatore"),
            switch("Equalizzatore acceso", s.own.eq_on, Some(Message::EqOn(!s.own.eq_on)))
                .description("Bassi, medi e alti della voce cambiata, prima dell'uscita e dell'ascolto.")
                .view(look),
        ];
        if s.own.eq_on && !adv {
            eq_parts.push(hint(theme, "Per cambiare le bande accendi «Mostra regolazioni avanzate»."));
        }
        if s.own.eq_on && adv {
            let eq_bands = if s.own.eq.len() == 5 { s.own.eq.clone() } else { eq_default() };
            let names = ["Bassi (shelf)", "Medio-bassi", "Medi", "Presenza", "Alti (shelf)"];
            for (i, band) in eq_bands.iter().enumerate() {
                let [fv, gv, qv] = *band;
                eq_parts.push(
                    text(format!("Banda {} · {}", i + 1, names[i]))
                        .size(14)
                        .color(theme.secondary)
                        .into(),
                );
                eq_parts.push(
                    slider("Frequenza", u32::from(fv), 100, move |v| Message::Eq(i, 0, v))
                        .step(1)
                        .mark(false)
                        .shown(hz(eq_freq(fv)))
                        .on_release(Message::EqReleased)
                        .view(theme),
                );
                eq_parts.push(
                    slider("Guadagno", u32::from(gv), 48, move |v| Message::Eq(i, 1, v))
                        .step(1)
                        .mark(false)
                        .shown(format!("{:+.1} dB", eq_gain(gv)))
                        .on_release(Message::EqReleased)
                        .view(theme),
                );
                eq_parts.push(
                    slider("Q (larghezza)", u32::from(qv), 100, move |v| Message::Eq(i, 2, v))
                        .step(1)
                        .mark(false)
                        .shown(format!("{:.2}", eq_q(qv)))
                        .on_release(Message::EqReleased)
                        .view(theme),
                );
            }
                eq_parts.push(action(theme, "Azzera equalizzatore", Kind::Ghost, Some(Message::EqReset)).small().into());
        }
        let mut shortcut_parts: Vec<Element<'_, Message>> = vec![
            section(theme, "Scorciatoia"),
            dropdown(
                Drop::Hotkey,
                hotkey::NAMES.iter().map(|n| (*n).to_owned()).collect(),
                Some(usize::from(s.hotkey).min(hotkey::NAMES.len() - 1)),
            ),
            hint(theme, "Accende e spegne il cambiavoce anche in secondo piano, dentro i giochi e Discord."),
        ];
        if (4..=7).contains(&s.hotkey) {
            shortcut_parts.push(hint(
                theme,
                "Un tasto da solo non arriva più agli altri programmi finché il cambiavoce è aperto (nei giochi, per esempio). Con Ctrl+Alt è più sicuro.",
            ));
        }
        let shortcut = form::group(shortcut_parts);
        let mut side_parts: Vec<Element<'_, Message>> = vec![devices, form::rule(theme), delay];
        if adv {
            side_parts.push(delay_fine);
        }
        side_parts.extend([
            form::rule(theme),
            knobs,
            form::rule(theme),
            form::group(eq_parts),
            form::rule(theme),
            shortcut,
            form::rule(theme),
        ]);
        side_parts.push(
            switch("Mostra regolazioni avanzate", adv, Some(Message::Advanced(!adv)))
                .description("Bande dell'equalizzatore, protezione delle consonanti, ritardo al millisecondo, scelta dell'index e tempi di calcolo.")
                .view(look),
        );
        let side = column(side_parts).spacing(16);
        let bottom = column![
            section(theme, "3 · Accendi"),
            switch("Ascoltami in cuffia", s.monitor, Some(Message::Monitor(!s.monitor)))
                .description("Con le casse rientra nel microfono: meglio le cuffie.")
                .view(look),
            if s.on {
                action(theme, "Spegni il cambiavoce", Kind::Plain, Some(Message::On(false))).wide(42.0)
            } else {
                action(theme, "Accendi il cambiavoce", Kind::Primary, Some(Message::On(true))).wide(42.0)
            },
            hint(
                theme,
                if s.on && matches!(engine::state(), engine::State::NoModel | engine::State::Failed) {
                    format!("Acceso, ma senza una voce pronta Discord sente silenzio. Scorciatoia: {hotkey_name}")
                } else if s.on {
                    format!("Scorciatoia: {hotkey_name}")
                } else {
                    format!("Spento: Discord sente silenzio. Scorciatoia: {hotkey_name}")
                },
            ),
        ]
        .spacing(10);
        (main.into(), side.into(), bottom.into())
    }

    fn view(&self, size: Size) -> Element<'_, Message> {
        let theme = &self.theme;
        let look = Look {
            theme,
            icons: &self.icons,
            window: size,
            neon: 0,
            neon_tint: None,
        };
        let s = &self.saved;
        let training = s.tab == 1;
        let (main, side, bottom) = if training { self.training_view(look) } else { self.live_view(look) };
        let main: Element<'_, Message> = if self.guide {
            // The guide names VB-CABLE's ends: those of the cable chosen, if
            // it's another.
            let cable = s.output.as_deref().filter(|o| is_cable(o));
            let ends = cable.and_then(|o| cable_mic(o, &self.inputs).map(|mic| (o, mic)));
            let steps = (if training { HELP_TRAIN } else { HELP_LIVE }).lines().fold(column![].spacing(5), |c, line| {
                let line = match &ends {
                    Some((out, mic)) => line.replace("«CABLE Input»", &format!("«{out}»")).replace("«CABLE Output»", &format!("«{mic}»")),
                    None => line.to_owned(),
                };
                c.push(text(line).size(14).color(theme.text))
            });
            column![
                wet(
                    theme,
                    &self.dried[5],
                    column![
                        row![
                            text("Come si usa").size(18).color(theme.text).width(Length::Fill),
                            action(theme, "Ho capito", Kind::Plain, Some(Message::Guide(false))).small(),
                        ]
                        .align_y(Alignment::Center),
                        steps,
                    ]
                    .spacing(10),
                ),
                main,
            ]
            .spacing(18)
            .into()
        } else {
            main
        };
        let help = action(theme, if self.guide { "Nascondi la guida" } else { "Come si usa?" }, Kind::Ghost, Some(Message::Guide(!self.guide))).small();
        let about = if training {
            "insegna una voce nuova dalle tue registrazioni"
        } else {
            "cambia la tua voce in tempo reale, per Discord e i giochi"
        };
        // Without room for all, the tabs and the guide matter more.
        let about = (size.width >= 1000.0).then(|| text(about).size(13).color(theme.muted).wrapping(text::Wrapping::None));
        let header = container(
            row![
                // The heart is there.
                Space::new().width(16),
                text("Cambiavoce").size(22).font(fonts::BOLD).color(theme.text),
                about,
                container(Space::new()).width(Length::Fill),
                container(choices_within(theme, &["Dal vivo", "Addestra una voce"], usize::from(s.tab.min(1)), 280.0, Message::Tab)).width(280),
                help,
            ]
            .spacing(14)
            .align_y(Alignment::Center),
        )
        .padding(Padding { top: 10.0, bottom: 10.0, left: 18.0, right: 18.0 })
        .width(Length::Fill);
        let blood = blood_vicini::sangue::Look { film: 7.0, drops: 1.8, heart: (25.0, 30.0), size: 36.0, cell: 1.0, ..Default::default() };
        let header = ground(vein::over(&self.header_blood, blood, header), theme.stage).width(Length::Fill);
        let bar = backcord_iced_kit::style::scrollbar(theme);
        // Under the last line there's the pool.
        let left = container(main).padding(Padding { top: 20.0, bottom: 26.0, left: 18.0, right: 18.0 }).width(Length::Fill);
        let left = ground(scroll_view(left).style(bar).height(Length::Fill), theme.stage)
            .width(Length::Fill)
            .height(Length::Fill);
        let right = ground(
            column![
                scroll_view(container(side).padding(Padding { top: 20.0, bottom: 18.0, left: 18.0, right: 18.0 })).style(bar).height(Length::Fill),
                form::rule(theme),
                vein::dried(&self.dried[4], (3.5, 0.0), 0.0, container(bottom).padding(Padding { top: 20.0, bottom: 22.0, left: 18.0, right: 18.0 })),
            ],
            theme.panel,
        )
        .width(380)
        .height(Length::Fill);
        let divider = ground(Space::new(), theme.line).width(1).height(Length::Fill);
        let ink = theme.text;
        container(column![header, form::rule(theme), vein::dried(&self.dried[2], (0.0, 6.0), 0.0, row![vein::dried(&self.dried[0], (4.0, 0.0), 0.0, left), divider, vein::dried(&self.dried[1], (4.5, 0.0), 0.0, right)].height(Length::Fill))])
            .width(Length::Fill)
            .height(Length::Fill)
            .style(move |_| container::Style {
                text_color: Some(ink),
                ..container::Style::default()
            })
            .into()
    }
}

/// The command line's words reach the console it was started from: the
/// window app has none of its own, so without this they'd go nowhere.
#[cfg(windows)]
fn attach_console() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AttachConsole(process: u32) -> i32;
    }
    // SAFETY: a plain Win32 call; ATTACH_PARENT_PROCESS is u32::MAX.
    unsafe {
        AttachConsole(u32::MAX);
    }
}

#[cfg(not(windows))]
fn attach_console() {}

/// A file of 32-bit floats, for the command line; it ends the program with
/// a line saying why if the file can't be read.
fn read_f32(path: &str) -> Vec<f32> {
    match std::fs::read(path) {
        Ok(bytes) => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        Err(e) => {
            eprintln!("non riesco a leggere {path}: {e}");
            std::process::exit(1);
        }
    }
}

fn view(w: &Window) -> Element<'_, Message> {
    w.app.view(w.size)
}

struct Window {
    app: App,
    size: Size,
}

fn main() -> iced::Result {
    // A crash leaves its reason in errore.txt next to the settings: the
    // window has no console to print it to.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current().name().unwrap_or("?").to_owned();
        let trace = std::backtrace::Backtrace::force_capture();
        let line = format!(
            "{} · thread {thread}: {info}\n{trace}\n\n",
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
        );
        let path = engine::data_dir().join("errore.txt");
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = std::io::Write::write_all(&mut f, line.as_bytes());
        }
        default_hook(info);
    }));
    const CLI: [&str; 6] = ["--deriva", "--simula", "--converti", "--prepara-beatrice", "--prepara-ambiente", "--addestra"];
    if std::env::args().any(|a| CLI.contains(&a.as_str())) {
        attach_console();
    }
    if let Some(i) = std::env::args().position(|a| a == "--deriva") {
        // --deriva PPM: a 440 Hz tone through the output's player with the
        // two clocks PPM apart; how full the ring stays, and the biggest
        // jump between samples (a click would show).
        let ppm: f64 = std::env::args().nth(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let rate = 48_000usize;
        let mut player = engine::Player::default();
        let mut q = std::collections::VecDeque::new();
        let mut out = vec![0f32; 480];
        let (mut made, mut owed) = (0usize, 0f64);
        let tone = |n: usize| (n as f64 * 440.0 * std::f64::consts::TAU / rate as f64).sin() as f32 * 0.5;
        let (mut last, mut jump, mut fills) = (0f32, 0f32, Vec::new());
        for tick in 0..(rate / 480 * 600) {
            // The input makes 480 samples each tick, plus the drift.
            owed += 480.0 * (1.0 + ppm / 1e6);
            let n = owed as usize;
            owed -= n as f64;
            for _ in 0..n {
                q.push_back(tone(made));
                made += 1;
            }
            player.pull(&mut q, &mut out, rate);
            if tick > 100 {
                for &v in &out {
                    jump = jump.max((v - last).abs());
                    last = v;
                }
            } else if let Some(&v) = out.last() {
                last = v;
            }
            if tick % (rate / 480 * 60) == 0 {
                fills.push(q.len() * 1000 / rate);
            }
        }
        println!("ppm {ppm}: riempimento ogni minuto (ms) {fills:?}, salto massimo {jump:.4} (un tono pulito arriva a {:.4})", 0.5 * (440.0 * std::f64::consts::TAU / rate as f64).sin());
        return Ok(());
    }
    if let Some(i) = std::env::args().position(|a| a == "--simula") {
        let args: Vec<String> = std::env::args().skip(i + 1).collect();
        if args.len() < 2 {
            eprintln!("uso: cambiavoce --simula VOCE.pth AUDIO.f32 [INDEX]");
            std::process::exit(2);
        }
        let once = read_f32(&args[1]);
        let input: Vec<f32> = once.iter().chain(&once).chain(&once).copied().collect();
        engine::KEY.store(-12, Ordering::SeqCst);
        engine::ON.store(true, Ordering::SeqCst);
        engine::set_model(Some(PathBuf::from(&args[0])), args.get(2).map(PathBuf::from));
        let report = engine::simulate(&input, &[160, 120, 240]);
        let _ = std::fs::create_dir_all(engine::data_dir());
        let _ = std::fs::write(engine::data_dir().join("simula.txt"), report);
        return Ok(());
    }
    if let Some(i) = std::env::args().position(|a| a == "--converti") {
        let args: Vec<String> = std::env::args().skip(i + 1).collect();
        if args.len() < 3 {
            eprintln!("uso: cambiavoce --converti VOCE ENTRATA.f32 USCITA [INDEX]");
            std::process::exit(2);
        }
        let (pth, wav_in, wav_out) = (&args[0], &args[1], &args[2]);
        let index = args.get(3).map(PathBuf::from);
        let input = read_f32(wav_in);
        engine::KEY.store(std::env::var("KEY").ok().and_then(|k| k.parse().ok()).unwrap_or(0), Ordering::SeqCst);
        for ms in [40u32, 80, 160] {
            let t = std::time::Instant::now();
            let path = std::path::Path::new(pth);
            let out = if beatrice::is_voice(path) {
                let key = std::env::var("KEY").ok().and_then(|k| k.parse().ok()).unwrap_or(0.0);
                beatrice::convert_file(path, &input, ms, key)
            } else {
                engine::convert_file(path, index.as_deref(), &input, ms)
            };
            let out = match out {
                Ok(out) => out,
                Err(e) => {
                    eprintln!("{ms} ms: conversione non riuscita: {e:#}");
                    std::process::exit(1);
                }
            };
            eprintln!("{ms} ms: {:?}", t.elapsed());
            let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
            let to = format!("{wav_out}-{ms}.f32");
            if let Err(e) = std::fs::write(&to, bytes) {
                eprintln!("non riesco a scrivere {to}: {e}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }
    if std::env::args().any(|a| a == "--prepara-beatrice") {
        let result = addestra::setup_beatrice_now();
        if let Err(e) = &result {
            eprintln!("{e:#}");
        }
        std::process::exit(i32::from(result.is_err()));
    }
    if std::env::args().any(|a| a == "--prepara-ambiente") {
        let result = addestra::run_now(None);
        if let Err(e) = &result {
            eprintln!("{e:#}");
        }
        std::process::exit(i32::from(result.is_err()));
    }
    if let Some(i) = std::env::args().position(|a| a == "--addestra") {
        // --addestra NOME CARTELLA [--v1] [--sr 40000] [--epoche N] [--batch B]
        // [--ogni N] [--solo-index] [--da-zero]; il registro in addestramento.
        let args: Vec<String> = std::env::args().skip(i + 1).collect();
        let flag = |f: &str| args.iter().any(|a| a == f);
        let value = |f: &str| {
            args.iter()
                .position(|a| a == f)
                .and_then(|j| args.get(j + 1))
                .and_then(|v| v.parse::<u32>().ok())
        };
        let job = addestra::Job {
            name: args.first().cloned().unwrap_or_default(),
            dataset: PathBuf::from(args.get(1).cloned().unwrap_or_default()),
            version_two: !flag("--v1"),
            sr: value("--sr").unwrap_or(40_000),
            epochs: value("--epoche").unwrap_or(200),
            // The same choice as the window's: Beatrice's own rule.
            batch: value("--batch")
                .unwrap_or_else(|| {
                    let memory = addestra::nvidia().map(|g| g.1);
                    if flag("--beatrice") { beatrice_batch(memory) } else { memory.map_or(4, addestra::batch_for) }
                })
                .max(1),
            save_every: value("--ogni").unwrap_or(25),
            train: !flag("--solo-index"),
            fresh: flag("--da-zero"),
            base: value("--base").map_or(2, |b| (b as usize).min(addestra::BASES.len() - 1)),
            auto_stop: !flag("--senza-arresto"),
            beatrice: flag("--beatrice"),
            steps: value("--passi").map_or(10_000, |p| p.clamp(1000, 30_000)),
            mode: value("--modo").map_or(1, |m| m.min(2) as u8),
        };
        let result = addestra::run_now(Some(job));
        if let Err(e) = &result {
            eprintln!("{e:#}");
        }
        std::process::exit(i32::from(result.is_err()));
    }
    backcord_iced_kit::renderer::choose(false);
    fonts::install(&[]);
    iced::application(
        || {
            let (app, task) = App::boot();
            (
                Window {
                    app,
                    size: Size::new(1180.0, 820.0),
                },
                task,
            )
        },
        |w: &mut Window, m: Message| w.app.update(m),
        view,
    )
    .title(|_: &Window| "Cambiavoce".to_owned())
    .subscription(|w: &Window| w.app.subscription())
    .theme(|w: &Window| w.app.theme.iced())
    .default_font(fonts::REGULAR)
    .window(iced::window::Settings {
        size: Size::new(1180.0, 820.0),
        min_size: Some(Size::new(780.0, 520.0)),
        icon: iced::window::icon::from_rgba(include_bytes!("../assets/icona-64.rgba").to_vec(), 64, 64).ok(),
        ..Default::default()
    })
    .run()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index_for<'a>(voice: &str, names: &'a [String]) -> Option<&'a str> {
        super::index_for(voice, names, |_| std::time::UNIX_EPOCH)
    }

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|n| (*n).to_owned()).collect()
    }

    #[test]
    fn each_voice_finds_its_own_index() {
        // Names as RVC and its forks leave them.
        let dir = names(&[
            "Drago68-new.pth",
            "Museo-4-SPECIAL-Ita-Narratore.index",
            "LA-VOCE-DELLA-RADIO-V1.index",
            "Strega-Del-bosco-Ita-dub.index",
            "Folletto2025.index",
            "added_IVF1643_Flat_nprobe_1_Drago68-new_v2.index",
            "added_IVF1818_Flat_nprobe_1_robot89-300_v2.index",
            "added_IVF2182_Flat_nprobe_1_fata.index",
            "added_IVF4271_Flat_nprobe_1_capitano_v2.index",
            "added_IVF641_Flat_nprobe_1_Luna's-Stories_v2.index",
            "fata.pth",
        ]);
        for (voice, index) in [
            ("Drago68-new.pth", "added_IVF1643_Flat_nprobe_1_Drago68-new_v2.index"),
            ("Museo-4-SPECIAL-Ita-Narratore_300e_11100s.pth", "Museo-4-SPECIAL-Ita-Narratore.index"),
            ("LA-VOCE-DELLA-RADIO-V1_300e_9000s.pth", "LA-VOCE-DELLA-RADIO-V1.index"),
            ("Luna's-Stories.pth", "added_IVF641_Flat_nprobe_1_Luna's-Stories_v2.index"),
            ("Strega-Del-bosco-Ita-dub_300e_12600s.pth", "Strega-Del-bosco-Ita-dub.index"),
            ("Folletto2025_e500_s3500.pth", "Folletto2025.index"),
            ("fata.pth", "added_IVF2182_Flat_nprobe_1_fata.index"),
            ("capitano.pth", "added_IVF4271_Flat_nprobe_1_capitano_v2.index"),
            ("robot89-300.pth", "added_IVF1818_Flat_nprobe_1_robot89-300_v2.index"),
        ] {
            assert_eq!(index_for(voice, &dir), Some(index), "{voice}");
        }
        for voice in ["ed.pth", "ata.pth", "robot89.pth", "added.beatrice", "Folletto.pth"] {
            assert_eq!(index_for(voice, &dir), None, "{voice}");
        }
    }

    #[test]
    fn an_index_of_another_voice_is_not_taken() {
        let others = names(&[
            "mario2.index",
            "super_mario.index",
            "added_IVF10_Flat_nprobe_1_mario2.index",
            "added_IVF10_Flat_nprobe_1_mario2_v2.index",
            "added_IVF10_Flat_nprobe_1_super_mario.index",
            "added_IVF10_Flat_nprobe_1_super_mario_v2.index",
        ]);
        assert_eq!(index_for("mario.pth", &others), None);
        assert_eq!(index_for("mario_300e_100s.pth", &others), None);
        assert_eq!(index_for("mario2.pth", &others), Some("mario2.index"));
    }

    #[test]
    fn the_full_name_comes_before_the_one_without_its_tag() {
        let dir = names(&["mario.index", "added_IVF10_Flat_nprobe_1_mario_e5_s10_v2.index"]);
        assert_eq!(index_for("mario_e5_s10.pth", &dir), Some("added_IVF10_Flat_nprobe_1_mario_e5_s10_v2.index"));
        assert_eq!(index_for("mario_e6_s12.pth", &dir), Some("mario.index"));
        for untagged in ["mario", "mario_e_s", "mario_v2", "mario_300e", "_300e_100s", "mario_one_two"] {
            assert_eq!(without_training_tag(untagged), None, "{untagged}");
        }
    }

    #[test]
    fn old_settings_become_the_chosen_voices() {
        let old = r#"{"voice":"fata.pth","index":null,"input":"Mic","output":"CABLE Input","on":true,"key":12,
            "block":160,"index_rate":70,"protect":20,"volume":120,"gate":-40,"hotkey":2,"eq_on":true,
            "eq":[[20,30,24],[37,24,34],[57,24,34],[77,24,34],[90,24,24]],"formant":-2,"speaker":1,"train_name":"x"}"#;
        let mut s: Saved = serde_json::from_str(old).unwrap();
        normalize(&mut s);
        let own = VoiceSettings {
            key: 12,
            index: None,
            index_rate: 70,
            protect: 20,
            volume: 120,
            loudness: 0,
            formant: -2,
            speaker: 1,
            eq_on: true,
            eq: vec![[20, 30, 24], [37, 24, 34], [57, 24, 34], [77, 24, 34], [90, 24, 24]],
        };
        assert_eq!(s.own, own);
        assert_eq!((s.block, s.gate, s.hotkey, s.on), (160, -40, 2, true));
        assert!(s.per_voice.is_empty());
        // Another voice, and the file written and read again.
        assert!(s.switch(Some("capitano.pth".to_owned())));
        assert_eq!(s.own, VoiceSettings::default());
        let mut s: Saved = serde_json::from_slice(&serde_json::to_vec(&s).unwrap()).unwrap();
        assert_eq!(s.voice.as_deref(), Some("capitano.pth"));
        assert_eq!((s.block, s.gate, s.hotkey, s.on), (160, -40, 2, true));
        assert!(s.switch(Some("fata.pth".to_owned())));
        assert_eq!(s.own, own);
    }

    #[test]
    fn an_empty_file_gives_the_defaults() {
        let s: Saved = serde_json::from_str("{}").unwrap();
        assert_eq!(s.own, VoiceSettings::default());
        assert_eq!((s.block, s.gate, s.train_epochs), (80, -55, 200));
    }

    #[test]
    fn each_voice_keeps_its_settings() {
        let mut s = Saved::default();
        assert!(s.switch(Some("a.pth".to_owned())));
        s.own.key = 5;
        s.own.loudness = 40;
        s.own.index = Some(String::new());
        let a = s.own.clone();
        // The same voice again changes nothing.
        assert!(!s.switch(Some("a.pth".to_owned())));
        assert_eq!(s.own, a);
        assert!(s.switch(Some("b.beatrice".to_owned())));
        assert_eq!(s.own, VoiceSettings::default());
        s.own.formant = 3;
        // The voices gone: their settings wait for them.
        assert!(s.switch(None));
        assert_eq!(s.own, VoiceSettings::default());
        assert!(s.switch(Some("a.pth".to_owned())));
        assert_eq!(s.own, a);
        assert!(s.switch(Some("b.beatrice".to_owned())));
        assert_eq!(s.own.formant, 3);
    }

    #[test]
    fn values_out_of_range_come_back_in() {
        let mut s = Saved::default();
        let bad = VoiceSettings { key: 100, index_rate: 200, loudness: 255, formant: 9, speaker: -3, eq: Vec::new(), ..VoiceSettings::default() };
        s.per_voice.insert("a.pth".to_owned(), bad);
        normalize(&mut s);
        let good = VoiceSettings { key: 24, index_rate: 100, loudness: 100, formant: 4, ..VoiceSettings::default() };
        assert_eq!(s.per_voice["a.pth"], good);
    }

    #[test]
    fn the_cables_other_end_is_named() {
        let inputs = names(&[
            "Microfono (Realtek Audio)",
            "CABLE Output (VB-Audio Virtual Cable)",
            "CABLE-A Output (VB-Audio Cable A)",
            "Line 1 (Virtual Audio Cable)",
            "Voicemeeter Out B1 (VB-Audio Voicemeeter VAIO)",
            "Voicemeeter Out B2 (VB-Audio Voicemeeter VAIO)",
        ]);
        let mic = |o: &str| cable_mic(o, &inputs);
        assert_eq!(mic("CABLE-A Input (VB-Audio Cable A)").as_deref(), Some("CABLE-A Output (VB-Audio Cable A)"));
        assert_eq!(mic("CABLE In 16ch (VB-Audio Virtual Cable)").as_deref(), Some("CABLE Output (VB-Audio Virtual Cable)"));
        assert_eq!(mic("Line 1 (Virtual Audio Cable)").as_deref(), Some("Line 1 (Virtual Audio Cable)"));
        // Two ends it could be: none is named.
        assert_eq!(mic("Voicemeeter Input (VB-Audio Voicemeeter VAIO)"), None);
        // Before the microphones are listed, VB-Audio's rule.
        assert_eq!(cable_mic("CABLE Input", &[]).as_deref(), Some("CABLE Output"));
        assert!(!is_cable("Cuffie (Realtek Audio)"));
        let outputs = names(&["Cuffie (Realtek Audio)", "CABLE Input (VB-Audio Virtual Cable)"]);
        assert!(discord_hint(Some("CABLE-A Input (VB-Audio Cable A)"), &outputs, &inputs).contains("«CABLE-A Output (VB-Audio Cable A)»"));
        assert!(discord_hint(None, &outputs, &inputs).contains("«CABLE Output (VB-Audio Virtual Cable)»"));
    }

    #[test]
    fn interruptions_count_from_when_the_voice_has_settled() {
        let start = Instant::now();
        let at = |s: u64| start + Duration::from_secs(s);
        let live = || Some((Some("a.pth".to_owned()), 80));
        let mut d = Dropouts::default();
        d.update(live(), 5, at(0));
        // The start's own gap isn't counted.
        d.update(live(), 6, at(1));
        d.update(live(), 6, at(3));
        assert!(d.words(at(3)).contains("nessuna"));
        d.update(live(), 8, at(10));
        d.update(live(), 8, at(20));
        assert_eq!(d.count, 2);
        assert!(d.words(at(20)).ends_with("2, l'ultima 10 s fa."));
        // Off and on again, or another block: from nothing.
        d.update(None, 9, at(21));
        d.update(live(), 9, at(22));
        assert_eq!((d.count, d.last), (0, None));
        d.update(live(), 9, at(30));
        d.update(live(), 10, at(31));
        assert_eq!(d.count, 1);
        d.update(Some((Some("a.pth".to_owned()), 100)), 11, at(32));
        assert_eq!(d.count, 0);
    }

    #[test]
    fn an_index_goes_to_the_voice_it_matches_best() {
        let dir = names(&["fata.pth", "fata (2).pth", "fata (2).index", "robot89.pth", "robot89-300_300e_100s.pth", "robot89-300.index"]);
        assert_eq!(index_for("fata.pth", &dir), None);
        assert_eq!(index_for("fata (2).pth", &dir), Some("fata (2).index"));
        assert_eq!(index_for("robot89.pth", &dir), None);
        assert_eq!(index_for("robot89-300_300e_100s.pth", &dir), Some("robot89-300.index"));
        // With no other voice to claim it, it's still found.
        assert_eq!(index_for("mario.pth", &names(&["mario.pth", "mario_old.index"])), Some("mario_old.index"));
    }

    #[test]
    fn the_newest_version_of_an_index_is_taken() {
        let dir = names(&["added_IVF9_Flat_nprobe_1_mario_v1.index", "added_IVF9_Flat_nprobe_1_mario_v2.index"]);
        for (newest, i) in [("_v1.index", 0), ("_v2.index", 1)] {
            let modified = |n: &str| std::time::UNIX_EPOCH + Duration::from_secs(u64::from(n.ends_with(newest)));
            assert_eq!(super::index_for("mario.pth", &dir, modified), Some(dir[i].as_str()));
        }
    }

    #[test]
    fn a_lost_index_gives_way_to_the_automatic_one() {
        let with = |i: Option<&str>| VoiceSettings { index: i.map(str::to_owned), ..VoiceSettings::default() };
        let mut own = with(Some("x/a.index"));
        assert!(!own.drop_lost_index(|_| true));
        assert_eq!(own, with(Some("x/a.index")));
        assert!(own.drop_lost_index(|_| false));
        assert_eq!(own, with(None));
        // "None" chosen by hand isn't a lost file.
        let mut own = with(Some(""));
        assert!(!own.drop_lost_index(|_| false));
        assert_eq!(own, with(Some("")));
    }

    #[test]
    fn settings_made_before_any_voice_go_to_the_first() {
        let mut s: Saved = serde_json::from_str(r#"{"voice":null,"index":"x/a.index","key":12,"volume":120,"speaker":2}"#).unwrap();
        assert!(s.switch(Some("a.pth".to_owned())));
        assert_eq!(s.own, VoiceSettings { key: 12, volume: 120, ..VoiceSettings::default() });
        // The next one starts from the defaults.
        assert!(s.switch(Some("b.pth".to_owned())));
        assert_eq!(s.own, VoiceSettings::default());
        // What a voice has stored wins over what was set without any.
        assert!(s.switch(None));
        s.own.key = -5;
        assert!(s.switch(Some("a.pth".to_owned())));
        assert_eq!(s.own.key, 12);
    }

    #[test]
    fn an_index_at_zero_is_said_to_be_unused() {
        assert!(index_words(None, Some("a.index"), 0, false, false).contains("non viene usato"));
        assert!(index_words(None, Some("a.index"), 0, true, false).contains("a.index"));
        assert!(index_words(None, Some("a.index"), 50, false, false).contains("somiglia di più"));
        assert!(index_words(None, Some("a.index"), 50, false, true).contains("non si può usare"));
        assert!(index_words(Some(""), None, 0, false, false).contains("scelto a mano"));
    }
}
