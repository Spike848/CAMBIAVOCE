//! The blood of the window: areas of living liquid (`blood_vicini::sangue`)
//! behind what they hold, with hearts that beat with the microphone. They
//! live only while the window is in front: behind a game they stand still
//! and cost nothing. They also rest when nothing happens for a while, and
//! with Windows's animations off.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use backcord_iced_kit::widgets::{At, Hooks, Inner, Renderer, Wrap};
use blood_vicini::sangue::{self, Look};
use iced::advanced::image::{self as raster, Handle};
use iced::advanced::{Renderer as _, Shell, image::Renderer as _};
use iced::{Element, Event, Point, Radians, Rectangle, Size, mouse, window};

use crate::engine;

/// Without voice, mouse or keys for this long, it comes to rest.
const REST: Duration = Duration::from_secs(25);

/// Cells across and down: a picture costs by its area here, and most of what
/// moves is a thin film at the top.
const PIECE: (usize, usize) = (128, 16);

/// The window is in front.
static FRONT: AtomicBool = AtomicBool::new(true);

pub fn in_front() -> bool {
    FRONT.load(Ordering::Relaxed)
}

/// One area, kept by the app: the view is made anew at each message.
pub struct Vein(RefCell<Kept>);

struct Kept {
    blood: sangue::Vein,
    /// The picture in pieces of [`PIECE`] cells: a new one, and its place
    /// on screen painted again, only where something moved.
    pieces: Vec<Handle>,
    of: (usize, usize),
    last: Instant,
    touched: Instant,
    front: bool,
    motion: bool,
    press: bool,
}

impl Default for Vein {
    fn default() -> Self {
        let now = Instant::now();
        Self(RefCell::new(Kept {
            blood: sangue::Vein::default(),
            pieces: Vec::new(),
            of: (0, 0),
            last: now,
            touched: now,
            front: true,
            motion: animations(),
            press: false,
        }))
    }
}

/// "Effetti di animazione" of Windows.
fn animations() -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::{SPI_GETCLIENTAREAANIMATION, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, SystemParametersInfoW};
        let mut on = 1i32;
        // SAFETY: SPI_GETCLIENTAREAANIMATION writes one BOOL.
        let read = unsafe { SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, Some((&raw mut on).cast()), SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0)) };
        read.is_err() || on != 0
    }
    #[cfg(not(windows))]
    true
}

/// How loud the microphone is, 0..1: a quiet room is 0.
pub fn pulse(db: i32) -> f32 {
    ((db as f32 + 55.0) / 45.0).clamp(0.0, 1.0)
}

fn level() -> f32 {
    pulse(engine::LEVEL_DB.load(Ordering::Relaxed))
}

impl Kept {
    /// The wait for its next step, if it moves.
    fn pace(&self, now: Instant, level: f32) -> Option<Duration> {
        let loud = level > 0.02;
        let awake = loud || now.saturating_duration_since(self.touched) < REST;
        (self.front && self.motion && awake).then_some(Duration::from_millis(if loud { 50 } else { 66 }))
    }
}

/// `child` over an area of blood. What the heart is over is left empty by
/// the child.
pub fn over<'a, M: 'a>(vein: &'a Vein, look: Look, child: impl Into<Element<'a, M, iced::Theme, Renderer>>) -> Element<'a, M, iced::Theme, Renderer> {
    Wrap::new(child, Under { vein, look, place: Place::Whole, corner: 0.0 }).into()
}

/// `child` with blood that ran there and stays: hanging from its top edge,
/// or a pool at its bottom, round as its corners. It lies over the child, so
/// what scrolls goes behind it and is never written on it. Painted once.
pub fn dried<'a, M: 'a>(vein: &'a Vein, (film, pool): (f32, f32), corner: f32, child: impl Into<Element<'a, M, iced::Theme, Renderer>>) -> Element<'a, M, iced::Theme, Renderer> {
    let look = Look { film, pool, drops: 0.0, cell: 1.0, ..Look::default() };
    let place = if film > 0.0 { Place::Top(film * 6.5 + 2.0) } else { Place::Bottom(pool * 2.0 + 2.0) };
    Wrap::new(child, Under { vein, look, place, corner }).into()
}

/// How much of the child has blood; only the whole is alive, and under it.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Whole,
    Top(f32),
    Bottom(f32),
}

struct Under<'a> {
    vein: &'a Vein,
    look: Look,
    place: Place,
    corner: f32,
}

impl<M> Hooks<M> for Under<'_> {
    type State = backcord_iced_kit::widgets::Stateless;

    fn update(&mut self, _: &mut Self::State, event: &Event, at: At, shell: &mut Shell<'_, M>, child: &mut Inner<'_, '_, M>) {
        if self.place != Place::Whole {
            child.update(shell);
            return;
        }
        let mut kept = self.vein.0.borrow_mut();
        let now = Instant::now();
        match event {
            Event::Window(window::Event::RedrawRequested(now)) => {
                if let Some(wait) = kept.pace(*now, level()).filter(|_| at.viewport.intersects(&at.bounds)) {
                    shell.request_redraw_at(*now + wait);
                }
            }
            Event::Window(window::Event::Unfocused) => {
                kept.front = false;
                FRONT.store(false, Ordering::Relaxed);
            }
            Event::Window(window::Event::Focused) => {
                (kept.front, kept.motion, kept.touched) = (true, animations(), now);
                FRONT.store(true, Ordering::Relaxed);
                shell.request_redraw();
            }
            Event::Mouse(_) | Event::Keyboard(_) => {
                if kept.pace(now, 0.0).is_none() && kept.front && kept.motion {
                    shell.request_redraw();
                }
                kept.touched = now;
                if matches!(event, Event::Mouse(mouse::Event::ButtonPressed(_))) && at.cursor.is_over(at.bounds) {
                    kept.press = true;
                }
            }
            _ => {}
        }
        drop(kept);
        child.update(shell);
    }

    fn draw(&self, _: &Self::State, renderer: &mut Renderer, at: At, child: &mut dyn FnMut(&mut Renderer)) {
        if self.place == Place::Whole {
            self.paint(renderer, at);
            // In a layer of its own: inside one, pictures go over the words.
            renderer.with_layer(at.bounds, |renderer| child(renderer));
        } else {
            child(renderer);
            self.paint(renderer, at);
        }
    }
}

impl Under<'_> {
    fn paint(&self, renderer: &mut Renderer, at: At) {
        let kept = &mut *self.vein.0.borrow_mut();
        let (now, level) = (Instant::now(), level());
        let mut bounds = at.bounds;
        match self.place {
            Place::Whole => {}
            Place::Top(tall) => bounds.height = tall.min(bounds.height),
            Place::Bottom(tall) => {
                let tall = tall.min(bounds.height);
                bounds.y += bounds.height - tall;
                bounds.height = tall;
            }
        }
        kept.blood.set((bounds.width, bounds.height), self.look);
        let pointer = at.cursor.position_in(bounds).map(|p| (p.x, p.y));
        if let Some(wait) = kept.pace(now, level).filter(|_| self.place == Place::Whole) {
            if let Some(at) = pointer.filter(|_| std::mem::take(&mut kept.press)) {
                kept.blood.splash(at, 12, 110.0);
            }
            let since = now.saturating_duration_since(kept.last);
            // Redraws for other reasons in between don't hurry it.
            if since + Duration::from_millis(12) >= wait {
                kept.blood.step(since.as_secs_f32().min(0.1), level, pointer);
                kept.last = now;
            }
        }
        let (width, height) = kept.blood.size();
        let fresh = kept.of != (width, height);
        kept.of = (width, height);
        let (cells, changed) = kept.blood.cells();
        let times = self.look.cell.max(1.0) as usize;
        let places = || (0..height).step_by(PIECE.1).flat_map(move |y| (0..width).step_by(PIECE.0).map(move |x| (x, y)));
        for (n, (x, y)) in places().enumerate() {
            let (right, bottom) = ((x + PIECE.0).min(width), (y + PIECE.1).min(height));
            let moved = |b: &[u32; 4]| {
                let b = b.map(|v| v as usize);
                b[0] < right && b[2] > x && b[1] < bottom && b[3] > y
            };
            if !fresh && !changed.iter().any(moved) {
                continue;
            }
            // 0xAARRGGBB is B, G, R, A in memory; every cell is full or empty.
            // Row by row: a byte at a time it cost more than painting them.
            // And as big as on screen: the renderer copies what it needn't
            // scale.
            let side = (right - x) * times * 4;
            let mut pixels = vec![0; side * (bottom - y) * times];
            for ((line, out), y) in cells.chunks_exact(width).skip(y).zip(pixels.chunks_exact_mut(side * times)).zip(y..) {
                let (first, others) = out.split_at_mut(side);
                for (cell, out) in line[x..right].iter().zip(first.chunks_exact_mut(times * 4)) {
                    for out in out.chunks_exact_mut(4) {
                        out.copy_from_slice(&cell.to_le_bytes());
                    }
                }
                let edge = if matches!(self.place, Place::Bottom(_)) { height - 1 - y } else { y };
                let down = self.corner - edge as f32 - 0.5;
                if down > 0.0 {
                    let cut = self.corner - (self.corner * self.corner - down * down).max(0.0).sqrt();
                    for (x, out) in (x..right).zip(first.chunks_exact_mut(times * 4)) {
                        if (x as f32 + 0.5) < cut || (width - x) as f32 - 0.5 < cut {
                            out.fill(0);
                        }
                    }
                }
                for other in others.chunks_exact_mut(side) {
                    other.copy_from_slice(first);
                }
            }
            backcord_iced_kit::canvas::finish(&mut pixels);
            let handle = Handle::from_rgba(((right - x) * times) as u32, ((bottom - y) * times) as u32, pixels);
            if n < kept.pieces.len() {
                kept.pieces[n] = handle;
            } else {
                kept.pieces.push(handle);
            }
        }
        kept.pieces.truncate(places().count());
        let cell = self.look.cell;
        renderer.with_layer(bounds, |renderer| {
            for ((x, y), handle) in places().zip(&kept.pieces) {
                let place = Rectangle::new(
                    Point::new(bounds.x + x as f32 * cell, bounds.y + y as f32 * cell),
                    Size::new((width - x).min(PIECE.0) as f32 * cell, (height - y).min(PIECE.1) as f32 * cell),
                );
                renderer.draw_image(
                    raster::Image {
                        handle: handle.clone(),
                        filter_method: raster::FilterMethod::Nearest,
                        rotation: Radians(0.0),
                        border_radius: iced::border::Radius::default(),
                        opacity: 1.0,
                        snap: true,
                    },
                    place,
                    bounds,
                );
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quiet_room_leaves_the_heart_calm() {
        assert_eq!(pulse(-100), 0.0);
        assert_eq!(pulse(-56), 0.0);
        assert!(pulse(-30) > 0.4 && pulse(-30) < 0.7);
        assert_eq!(pulse(0), 1.0);
    }

    #[test]
    fn it_moves_only_in_front_and_while_something_happens() {
        let vein = Vein::default();
        let mut kept = vein.0.borrow_mut();
        kept.motion = true;
        let now = kept.touched;
        let later = now + REST + Duration::from_secs(1);
        assert!(kept.pace(now, 0.0).is_some());
        assert!(kept.pace(later, 0.0).is_none(), "rests");
        assert!(kept.pace(later, 0.5) < kept.pace(now, 0.0), "faster with a voice");
        kept.front = false;
        assert!(kept.pace(now, 1.0).is_none(), "still behind a game");
        (kept.front, kept.motion) = (true, false);
        assert!(kept.pace(now, 1.0).is_none(), "still with the animations off");
    }
}