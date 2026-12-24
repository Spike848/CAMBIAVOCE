//! A global shortcut that switches the voice on and off from anywhere.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

pub const NAMES: [&str; 8] = [
    "Nessuna",
    "Ctrl+Alt+V",
    "Ctrl+Shift+V",
    "Ctrl+Alt+R",
    "F8",
    "F9",
    "F10",
    "Pausa",
];

static WANTED: AtomicU8 = AtomicU8::new(0);
/// False while the chosen shortcut couldn't be registered (another program
/// has it); the reason is also in the engine's NOTE.
static OK: AtomicBool = AtomicBool::new(true);

/// Whether the chosen shortcut works.
#[allow(dead_code)]
pub fn ok() -> bool {
    OK.load(Ordering::SeqCst)
}

pub fn set(choice: u8) {
    WANTED.store(choice, Ordering::SeqCst);
    start();
}

#[cfg(not(windows))]
fn start() {}

#[cfg(windows)]
fn start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let _ = std::thread::Builder::new().name("scorciatoia".into()).spawn(run);
}

#[cfg(windows)]
fn run() {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        HOT_KEY_MODIFIERS, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, RegisterHotKey, UnregisterHotKey,
    };
    use windows::Win32::UI::WindowsAndMessaging::{MSG, PM_REMOVE, PeekMessageW, WM_HOTKEY};
    let mut current = 0u8;
    // A shortcut another program held is tried again every few seconds,
    // so it works once that one lets it go.
    let mut again: Option<std::time::Instant> = None;
    loop {
        let wanted = WANTED.load(Ordering::SeqCst);
        if wanted != current || again.is_some_and(|at| std::time::Instant::now() >= at) {
            unsafe {
                let _ = UnregisterHotKey(None, 1);
            }
            let (mods, vk): (HOT_KEY_MODIFIERS, u32) = match wanted {
                1 => (MOD_CONTROL | MOD_ALT, u32::from(b'V')),
                2 => (MOD_CONTROL | MOD_SHIFT, u32::from(b'V')),
                3 => (MOD_CONTROL | MOD_ALT, u32::from(b'R')),
                4 => (HOT_KEY_MODIFIERS(0), 0x77),
                5 => (HOT_KEY_MODIFIERS(0), 0x78),
                6 => (HOT_KEY_MODIFIERS(0), 0x79),
                7 => (HOT_KEY_MODIFIERS(0), 0x13),
                _ => (HOT_KEY_MODIFIERS(0), 0),
            };
            // SAFETY: a thread hotkey, for this thread's own message queue.
            let registered = vk == 0 || unsafe { RegisterHotKey(None, 1, mods | MOD_NOREPEAT, vk) }.is_ok();
            OK.store(registered, Ordering::SeqCst);
            again = (!registered).then(|| std::time::Instant::now() + std::time::Duration::from_secs(3));
            crate::engine::set_note(
                crate::engine::NOTE_HOTKEY,
                if registered {
                    String::new()
                } else {
                    let name = NAMES.get(usize::from(wanted)).copied().unwrap_or("scelta");
                    format!("la scorciatoia {name} è già usata da un altro programma: scegline un'altra")
                },
            );
            current = wanted;
        }
        let mut msg = MSG::default();
        while unsafe { PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE) }.as_bool() {
            if msg.message == WM_HOTKEY {
                let on = crate::engine::ON.load(Ordering::SeqCst);
                crate::engine::ON.store(!on, Ordering::SeqCst);
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}
