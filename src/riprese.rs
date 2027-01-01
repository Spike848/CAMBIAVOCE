//! The README's GIFs: the app's own window, drawn off screen and driven
//! by its own buttons, frame by frame. No sound is played or recorded:
//! the microphone's level is a made-up voice's, and the times shown are
//! put together as the engine does, with the computing times measured on
//! an RTX 4080 SUPER. The training replays a real one's log.
//!
//! `CAMBIAVOCE_HOME=/tmp/r/casa HOME=/tmp/r RIPRESE=/tmp/r/gif cargo test
//! --release riprese -- --ignored --test-threads=1`, then assets/gif.py.
use super::*;
use iced::{Event, Point, mouse};
use iced_test::Simulator;

const VOICES: [&str; 6] = ["Capitano.pth", "Fata.pth", "Mostro.pth", "Narratore.pth", "Robot.pth", "Strega.beatrice"];

struct Reel {
    app: App,
    out: PathBuf,
    size: Size,
    at: Point,
    /// How far the right column is scrolled.
    scroll: f32,
    /// And the left one.
    scroll_left: f32,
    n: usize,
    talking: bool,
    track: String,
}

impl Reel {
    fn new(name: &str, size: Size) -> Self {
        let home = PathBuf::from(std::env::var_os("CAMBIAVOCE_HOME").expect("CAMBIAVOCE_HOME, a throwaway folder"));
        let out = PathBuf::from(std::env::var_os("RIPRESE").expect("RIPRESE, where the frames go")).join(name);
        let _ = std::fs::remove_dir_all(&out);
        std::fs::create_dir_all(&out).unwrap();
        std::fs::create_dir_all(home.join("voci")).unwrap();
        for v in VOICES {
            if v.ends_with(".pth") {
                std::fs::write(home.join("voci").join(v), b"").unwrap();
                std::fs::write(home.join("voci").join(v.replace(".pth", ".index")), b"").unwrap();
            }
        }
        fonts::install(&[]);
        engine::ON.store(false, Ordering::SeqCst);
        engine::STATE.store(2, Ordering::SeqCst);
        engine::LEVEL_DB.store(-62, Ordering::SeqCst);
        addestra::pose(|s| *s = addestra::Status::default());
        let mut saved = Saved {
            voice: Some("Narratore.pth".to_owned()),
            input: Some("Microfono (USB Audio)".to_owned()),
            output: Some("CABLE Input (VB-Audio Virtual Cable)".to_owned()),
            block: 160,
            first_run_done: true,
            ..Saved::default()
        };
        saved.own = VoiceSettings { key: -3, index_rate: 60, volume: 100, loudness: 40, ..VoiceSettings::default() };
        for (voice, key, index_rate, loudness, volume) in
            [("Fata.pth", 12, 75, 65, 90), ("Robot.pth", 0, 100, 0, 110), ("Mostro.pth", -12, 45, 80, 130), ("Capitano.pth", -5, 55, 30, 100)]
        {
            saved.per_voice.insert(voice.to_owned(), VoiceSettings { key, index_rate, loudness, volume, ..VoiceSettings::default() });
        }
        let app = App {
            saved,
            theme: sanguigno(),
            icons: Icons::default(),
            header_blood: vein::Vein::default(),
            heart: vein::Vein::default(),
            dried: Default::default(),
            open: None,
            voices: VOICES.map(str::to_owned).to_vec(),
            inputs: vec!["Microfono (USB Audio)".to_owned()],
            outputs: vec!["CABLE Input (VB-Audio Virtual Cable)".to_owned(), "Cuffie (USB Audio)".to_owned()],
            seen_finished: 0,
            gpu: Some(("NVIDIA GeForce RTX 4080 SUPER".to_owned(), 16_376)),
            dataset_info: String::new(),
            dataset_minutes: 0.0,
            guide: false,
            speakers: std::cell::RefCell::new((String::new(), Vec::new())),
            add_error: String::new(),
            last_setup: false,
            index_cache: std::cell::RefCell::new(None),
            env: (true, "PyTorch 2.11".to_owned(), false, String::new()),
            mic_seen: true,
            first_run: false,
            can_save: false,
            copying: false,
            devices_listed: true,
            last_index_only: false,
            dropouts: Dropouts::default(),
        };
        let reel = Self { app, out, size, at: Point::new(size.width * 0.45, size.height * 0.62), scroll: 0.0, scroll_left: 0.0, n: 0, talking: false, track: String::new() };
        reel.times();
        reel
    }

    fn ui(&self) -> Simulator<'_, Message> {
        let settings = iced::Settings { default_font: fonts::REGULAR, ..iced::Settings::default() };
        let mut ui = Simulator::with_size(settings, self.size, self.app.view(self.size));
        for (x, by) in [(self.size.width - 190.0, self.scroll), (200.0, self.scroll_left)] {
            if by > 0.0 {
                ui.point_at(Point::new(x, 200.0));
                // The first move only begins the gesture, the list holds back 8 px of the next.
                let moved = |y| Event::Mouse(mouse::Event::WheelScrolled { delta: mouse::ScrollDelta::Pixels { x: 0.0, y } });
                let _ = ui.simulate([moved(-1.0), moved(-by - 8.0), Event::Window(iced::window::Event::RedrawRequested(Instant::now()))]);
            }
        }
        ui.point_at(self.at);
        ui
    }

    /// The delay as the engine adds it up, for the length in use.
    fn times(&self) {
        let block = u32::from(self.app.saved.block);
        let compute = match block {
            160 => 27,
            100 => 23,
            _ => 22,
        };
        let algorithmic = engine::Stream::new(block, 40_000).algorithmic();
        engine::COMPUTE_MS.store(compute, Ordering::SeqCst);
        engine::LATENCY_MS.store(algorithmic + compute + 20 + 25, Ordering::SeqCst);
    }

    fn frame(&mut self, pressed: bool) {
        let t = self.n as f32 / 20.0;
        let level = if self.talking {
            // Syllables four or so a second, in phrases with a breath.
            let phrase = if t % 2.6 < 2.1 { 1.0 } else { 0.0 };
            let syllable = (t * 13.0).sin().abs() * 0.6 + (t * 5.3).sin().abs() * 0.4;
            -58.0 + phrase * (22.0 + 24.0 * syllable)
        } else {
            -62.0 + (t * 3.0).sin()
        };
        engine::LEVEL_DB.store(level as i32, Ordering::SeqCst);
        let theme = self.app.theme.iced();
        let shot = self.ui().snapshot(&theme).unwrap();
        assert!(shot.matches_image(self.out.join(format!("f{:04}", self.n))).unwrap());
        self.track.push_str(&format!("{} {} {}\n", self.at.x, self.at.y, u8::from(pressed)));
        std::fs::write(self.out.join("cursore.txt"), &self.track).unwrap();
        self.n += 1;
    }

    fn hold(&mut self, frames: usize) {
        for _ in 0..frames {
            self.frame(false);
        }
    }

    fn go(&mut self, to: Point, frames: usize) {
        let from = self.at;
        for i in 1..=frames {
            let k = i as f32 / frames as f32;
            let k = k * k * (3.0 - 2.0 * k);
            self.at = Point::new(from.x + (to.x - from.x) * k, from.y + (to.y - from.y) * k);
            self.frame(false);
        }
    }

    fn find(&self, words: &str) -> iced::Rectangle {
        let mut ui = self.ui();
        let found = ui.find(words).unwrap_or_else(|e| panic!("{words}: {e}"));
        found.visible_bounds().unwrap_or_else(|| panic!("{words} is out of sight"))
    }

    /// What a press where the pointer is does, through the window itself.
    fn press(&mut self) {
        let mut ui = self.ui();
        let _ = ui.simulate(iced_test::simulator::click());
        let messages: Vec<Message> = ui.into_messages().collect();
        for m in messages {
            let _ = self.app.update(m);
        }
        self.times();
    }

    fn click(&mut self, words: &str) {
        let to = self.find(words).center();
        self.go(to, 12);
        self.hold(2);
        self.press();
        self.frame(true);
        self.frame(true);
    }

    /// Another voice, with the moment it takes to load.
    fn voice(&mut self, name: &str) {
        self.click(name);
        engine::STATE.store(1, Ordering::SeqCst);
        self.hold(7);
        engine::STATE.store(2, Ordering::SeqCst);
    }
}

impl Reel {
    /// A slider of the right column, by its label, dragged to a fraction.
    fn drag(&mut self, label: &str, from: f32, to: f32, frames: usize) {
        let (left, width) = (self.size.width - 380.0 + 16.0, 346.0);
        let y = self.find(label).center().y + 24.0;
        self.go(Point::new(left + width * from, y), 12);
        for i in 1..=frames {
            let k = i as f32 / frames as f32;
            let k = k * k * (3.0 - 2.0 * k);
            self.at.x = left + width * (from + (to - from) * k);
            self.press();
            self.frame(true);
        }
    }
}

#[test]
#[ignore = "draws the README's frames"]
fn dal_vivo() {
    let mut r = Reel::new("dal-vivo", Size::new(1180.0, 700.0));
    r.scroll = 500.0;
    r.hold(10);
    r.click("Accendi il cambiavoce");
    r.talking = true;
    r.hold(16);
    for voice in ["Fata", "Mostro", "Robot", "Narratore"] {
        r.voice(voice);
        r.hold(24);
    }
}

#[test]
#[ignore = "draws the README's frames"]
fn ritardo() {
    let mut r = Reel::new("ritardo", Size::new(1000.0, 800.0));
    r.app.saved.on = true;
    r.talking = true;
    r.hold(10);
    for mode in ["Nitido", "Equilibrato", "Veloce", "Pulito"] {
        r.click(mode);
        r.hold(20);
    }
}

#[test]
#[ignore = "draws the README's frames"]
fn tonalita() {
    let mut r = Reel::new("tonalita", Size::new(1000.0, 700.0));
    r.app.saved.on = true;
    r.talking = true;
    r.scroll = 500.0;
    r.hold(8);
    r.click("Uomo → donna");
    r.hold(14);
    r.drag("Tonalità", 0.75, 0.3, 22);
    r.hold(8);
    r.drag("Somiglianza alla voce", 0.6, 0.95, 16);
    r.hold(8);
    r.click("Uguale");
    r.hold(16);
}

#[test]
#[ignore = "draws the README's frames"]
fn addestra() {
    let mut r = Reel::new("addestra", Size::new(960.0, 640.0));
    r.app.saved.tab = 1;
    r.app.saved.train_name = "Capitano".to_owned();
    r.app.saved.train_dir = Some("D:\\Registrazioni\\Capitano".to_owned());
    r.app.saved.train_epochs = 30;
    r.scroll_left = 400.0;
    r.at = Point::new(900.0, 610.0);
    let lines: Vec<&str> = include_str!("registro_prova.txt").lines().collect();
    let total = lines.len();
    for (i, line) in lines.iter().enumerate() {
        let mel = line.split("mel ").nth(1).and_then(|m| m.split(' ').next()).unwrap_or_default();
        for step in 1..=2 {
            addestra::pose(|s| {
                s.busy = true;
                s.what = "Addestro".to_owned();
                s.progress = Some((i as f32 + step as f32 / 2.0) / total as f32);
                s.detail = format!("epoca {} di {total} · passo {step} di 2 · mel {mel}", i + 1);
            });
            r.hold(2);
        }
        addestra::pose(|s| s.log.push_back((*line).to_owned()));
    }
    addestra::pose(|s| {
        s.busy = false;
        s.what = "Finito".to_owned();
        s.voice = Some("Capitano.pth".to_owned());
    });
    r.hold(40);
}

/// Every page and state, one picture each: to look at the design.
#[test]
#[ignore = "draws every page and state"]
fn quadri() {
    let shoot = |name: &str, size: (f32, f32), set: &dyn Fn(&mut Reel)| {
        let mut r = Reel::new(&format!("quadri/{name}"), Size::new(size.0, size.1));
        engine::ERROR.lock().unwrap().clear();
        engine::set_note(engine::NOTE_DEVICES, "");
        r.app.env = (true, "PyTorch 2.11".to_owned(), true, "PyTorch 2.8".to_owned());
        r.talking = true;
        set(&mut r);
        // The blood has the time to run.
        for _ in 0..14 {
            drop(r.ui().snapshot(&r.app.theme.iced()));
            std::thread::sleep(Duration::from_millis(70));
        }
        r.n = 7;
        r.frame(false);
    };
    let (usual, small, wide) = ((1180.0, 820.0), (820.0, 600.0), (1700.0, 1000.0));
    let on = |r: &mut Reel| r.app.saved.on = true;
    let train = |r: &mut Reel| {
        r.app.saved.tab = 1;
        r.app.saved.train_name = "Capitano".to_owned();
        r.app.saved.train_dir = Some("D:\\Registrazioni\\Capitano".to_owned());
    };
    let busy = |r: &mut Reel| {
        train(r);
        addestra::pose(|s| {
            s.busy = true;
            s.what = "Addestro".to_owned();
            s.progress = Some(0.42);
            s.detail = "epoca 12 di 30 · passo 1 di 2 · mel 17.2 · mancano circa 9 minuti".to_owned();
            s.log = include_str!("registro_prova.txt").lines().take(12).map(str::to_owned).collect();
        });
    };
    shoot("acceso", usual, &on);
    shoot("spento", usual, &|_| {});
    shoot("errore", usual, &|r| {
        r.app.saved.on = true;
        engine::STATE.store(3, Ordering::SeqCst);
        *engine::ERROR.lock().unwrap() = "Il file della voce è rovinato.".to_owned();
        engine::set_note(engine::NOTE_DEVICES, "Il microfono scelto non si trova.");
    });
    shoot("carico", usual, &|_| engine::STATE.store(1, Ordering::SeqCst));
    shoot("prima", usual, &|r| {
        (r.app.first_run, r.app.saved.first_run_done, r.app.saved.output, r.app.mic_seen) = (true, false, None, true);
    });
    shoot("vuoto", usual, &|r| {
        (r.app.voices, r.app.saved.voice) = (Vec::new(), None);
        engine::STATE.store(0, Ordering::SeqCst);
    });
    shoot("guida", usual, &|r| r.app.guide = true);
    shoot("tendina", usual, &|r| r.app.open = Some(Drop::Output));
    shoot("avanzate", usual, &|r| {
        (r.app.saved.on, r.app.saved.advanced, r.app.saved.own.eq_on, r.scroll) = (true, true, true, 620.0);
    });
    shoot("piccola", small, &on);
    shoot("stretta", (780.0, 820.0), &on);
    shoot("larga", wide, &on);
    shoot("addestra", usual, &train);
    shoot("addestra-prepara", usual, &|r| {
        r.app.saved.tab = 1;
        r.app.env = (false, String::new(), false, String::new());
    });
    shoot("addestra-corre", usual, &busy);
    shoot("addestra-corre-giu", usual, &|r| {
        busy(r);
        r.scroll_left = 500.0;
    });
    shoot("addestra-finito", usual, &|r| {
        train(r);
        r.scroll_left = 300.0;
        addestra::pose(|s| (s.what, s.voice) = ("Finito".to_owned(), Some("Capitano.pth".to_owned())));
    });
    shoot("addestra-fallito", usual, &|r| {
        train(r);
        r.scroll_left = 300.0;
        addestra::pose(|s| (s.what, s.failed, s.detail) = ("Addestro".to_owned(), true, "Memoria della scheda video finita.".to_owned()));
    });
    shoot("addestra-piccola", small, &busy);
}
