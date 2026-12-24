"""Addestra una voce RVC (v1 o v2, 32/40/48 kHz) per Cambiavoce.

Legge i dati che Cambiavoce ha preparato nella cartella dell'esperimento:
  0_gt/<id>.npy     l'audio alla frequenza del modello (float32)
  2_feat/<id>.npy   le caratteristiche HuBERT, 50 al secondo (float32, T x 256/768)
  3_f0/<id>.npy     l'intonazione a gradini 1..255, 100 al secondo (int64)
  4_f0nsf/<id>.npy  l'intonazione in Hz, 100 al secondo (float32)
e parte dai modelli pre-addestrati di RVC (f0G/f0D). Scrive su stdout una
riga JSON per ogni evento, che l'app legge per la barra e il registro.
Il modello piccolo (.pth da inferenza, lo stesso formato di RVC) va nella
cartella delle voci; i checkpoint completi restano nell'esperimento, per
riprendere.
"""
import argparse
import ctypes
import glob
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
import wave
import zlib
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

import commons
from mel import mel_spectrogram_torch, spec_to_mel_torch, spectrogram_torch
from models import (
    MultiPeriodDiscriminator,
    MultiPeriodDiscriminatorV2,
    SynthesizerTrnMs256NSFsid,
    SynthesizerTrnMs768NSFsid,
)


def finite(v):
    """NaN and infinities become null: JSON has no words for them."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [finite(x) for x in v]
    return v


def say(kind, **kw):
    kw["t"] = kind
    print(json.dumps(finite(kw), allow_nan=False), flush=True)


_OOM_TYPES = tuple(
    t for t in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
    if isinstance(t, type)
)


def is_oom(e):
    """The card's memory ran out, however PyTorch puts it."""
    if _OOM_TYPES and isinstance(e, _OOM_TYPES):
        return True
    text = str(e)
    return "out of memory" in text or "CUBLAS_STATUS_ALLOC_FAILED" in text


def load_config(version, sr):
    folder = "v2" if (version == "v2" and sr != "40k") else "v1"
    with open(os.path.join(HERE, "configs", folder, sr + ".json"), encoding="utf-8") as f:
        return json.load(f)


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


# --- Perdite, come RVC (losses.py) -----------------------------------------

def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss += torch.mean(torch.abs(rl.float().detach() - gl.float()))
    return loss * 2


def discriminator_loss(real, fake):
    loss = 0
    for dr, dg in zip(real, fake):
        loss += torch.mean((1 - dr.float()) ** 2) + torch.mean(dg.float() ** 2)
    return loss


def generator_loss(fake):
    loss = 0
    for dg in fake:
        loss += torch.mean((1 - dg.float()) ** 2)
    return loss


def kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    z_p, logs_q, m_p, logs_p, z_mask = (x.float() for x in (z_p, logs_q, m_p, logs_p, z_mask))
    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    return torch.sum(kl * z_mask) / torch.sum(z_mask)


# --- Convivenza col resto del PC ----------------------------------------------

# Per modalità: priorità del processo (Windows), priorità sulla scheda video
# (classe di scheduling WDDM: 0 idle, 1 sotto il normale, 2 normale), pausa
# dopo ogni passo in proporzione al passo, quota della memoria della scheda.
MODES = {
    0: (0x20, 2, 0.0, 0.80),
    1: (0x4000, 1, 0.15, 0.70),
    2: (0x40, 1, 1.0, 0.55),
}
MODE_NAMES = {0: "massima velocità", 1: "bilanciata", 2: "leggera"}


class Manners:
    """How much of the PC the training takes, changeable while it runs (the
    app writes MODO in the experiment), and the pause (the file PAUSA)."""

    def __init__(self, exp, mode, cuda, stop_file):
        self.mode_file = os.path.join(exp, "MODO")
        self.pause_file = os.path.join(exp, "PAUSA")
        self.stop_file = stop_file
        self.cuda = cuda
        self.mode = None
        self.checked = 0.0
        self.set(mode)

    def set(self, mode):
        mode = mode if mode in MODES else 1
        if mode == self.mode:
            return
        cpu, gpu, _, memory = MODES[mode]
        notes = []
        if os.name == "nt":
            try:
                kernel = ctypes.windll.kernel32
                kernel.OpenProcess.restype = ctypes.c_void_p
                kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                kernel.CloseHandle.argtypes = [ctypes.c_void_p]
                # A real handle: the scheduler of the card refuses the
                # pseudo-handle of GetCurrentProcess.
                me = kernel.OpenProcess(0x0200 | 0x1000, False, os.getpid())
                kernel.SetPriorityClass(me, cpu)
                kmt = ctypes.windll.gdi32.D3DKMTSetProcessSchedulingPriorityClass
                kmt.argtypes = [ctypes.c_void_p, ctypes.c_int]
                kmt.restype = ctypes.c_long
                status = kmt(me, gpu)
                kernel.CloseHandle(me)
                if status != 0:
                    notes.append("priorità sulla scheda non accettata (0x%08x)" % (status & 0xFFFFFFFF))
            except Exception as e:
                notes.append("priorità: %s" % e)
        if self.cuda:
            if self.mode is not None and MODES[self.mode][3] > memory:
                torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(memory)
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // (1 if mode == 0 else 4)))
        self.mode = mode
        say("modo", modo=mode, nome=MODE_NAMES[mode], note="; ".join(notes))

    def after_step(self, started):
        """After a step: the mode maybe changed, the pause in proportion,
        and the pause asked for."""
        now = time.time()
        if now - self.checked > 2.0:
            self.checked = now
            try:
                with open(self.mode_file, encoding="utf-8") as f:
                    self.set(int(f.read().strip() or "1"))
            except (OSError, ValueError):
                pass
        ratio = MODES[self.mode][2]
        if ratio > 0:
            # The card's queue emptied first, or the pause would leave it busy.
            if self.cuda:
                torch.cuda.synchronize()
            time.sleep(min(2.0, (time.time() - started) * ratio))
        if os.path.exists(self.pause_file):
            if self.cuda:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            say("pausa")
            while os.path.exists(self.pause_file) and not os.path.exists(self.stop_file):
                time.sleep(0.5)
            say("ripreso")


# --- Che cosa ha già imparato ---------------------------------------------------

class Halt(Exception):
    """Training can't go on: the message, in Italian, is for the user."""


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def patiently(action, *args):
    """Files just written are briefly held by the antivirus or the indexer:
    tried again for a few seconds, rather than losing the training."""
    for wait in (0.1, 0.2, 0.4, 0.8, 1.5, 2.0, 2.0):
        try:
            return action(*args)
        except PermissionError:
            time.sleep(wait)
    return action(*args)


def replace_whole(path, fill):
    """The file written aside and on the disk for real before it takes the
    place of the old one: a crash or a power cut leaves one or the other."""
    tmp = path + ".tmp"
    with patiently(open, tmp, "wb") as f:
        fill(f)
        f.flush()
        os.fsync(f.fileno())
    patiently(os.replace, tmp, path)


def write_json(path, value):
    replace_whole(path, lambda f: f.write(json.dumps(value).encode("utf-8")))


def copy_whole(source, path):
    with patiently(open, source, "rb") as s:
        replace_whole(path, lambda f: shutil.copyfileobj(s, f))


def read_manifest(path):
    """{piece: (fingerprint of its audio, recording it comes from)}, as the
    app wrote it; empty when there is none."""
    pieces = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t", 2)
                if len(parts) == 3:
                    pieces[parts[0]] = (parts[1], parts[2])
    except (OSError, ValueError):
        return {}
    return pieces


def measure_of(marks):
    """Names a set of pieces set apart: distances measured on different
    sets can't be compared."""
    return "%08x" % zlib.crc32("\n".join(sorted(marks)).encode("utf-8"))


class Plan:
    """Which pieces are set apart and from which epoch the asked ones count.
    The pieces change number when recordings are added, so they are known by
    the fingerprint of their audio, or else by recording and position."""

    def __init__(self, ids, now, before, state, story, done):
        """now and before: the manifests of the data and, if it changed since
        the last training, of the one before. state: what the last training
        left (stato.json); story: ascolto/storia.json, all there is of
        trainings older than stato.json. done: the epochs in the checkpoint."""
        usable = [i for i in ids if not i.startswith("mute")]
        self.pieces = now or {i: (i, "") for i in usable}
        self.usable = usable
        current = sorted({mark for mark, _ in self.pieces.values()})
        if state:
            apart = [tuple(h) for h in state["tenuti"]]
            seen, sources = set(state["visti"]), set(state["origini"])
            counts = state.get("quanti", {})
            changed = current != state["dati"]
            self.since = state["da"]
        else:
            then = before or self.pieces
            names = [i for i in story.get("pezzi", []) if i in then]
            apart = [self.who(then, i) for i in names]
            learned = [v for i, v in then.items() if i not in names]
            counts = self.count(then)
            seen, sources = {v[0] for v in learned}, {v[1] for v in learned}
            changed = bool(before) and current != sorted({mark for mark, _ in then.values()})
            self.since = 0
            if not before and not story:
                # The old app threw the history away when the data changed,
                # and then learned nothing: what it had learned from isn't known.
                changed = len(usable) >= 10
                seen, sources = set(), set()
        if done == 0:
            seen, sources, changed, self.since = set(), set(), False, 0
        self.changed = changed
        if changed:
            self.since = done
        self.current = current
        self.seen, self.sources = seen, sources
        self.story_measure = story.get("misura") or measure_of([h[0] for h in apart])
        self.held = self.choose(apart, counts)
        marks = {self.mark(i) for i in self.held}
        self.measure = measure_of(marks)
        # A recording can be there twice, under two names: the twins of a
        # piece set apart aren't learned either, or it would measure nothing.
        self.out = {i for i in usable if self.mark(i) in marks}

    @staticmethod
    def who(pieces, i):
        mark, source = pieces[i]
        return mark, source, i.split("_")[-1]

    @staticmethod
    def count(pieces):
        """How many pieces each recording was cut into."""
        counts = {}
        for _, source in pieces.values():
            counts[source] = counts.get(source, 0) + 1
        return counts

    def mark(self, i):
        return self.pieces.get(i, (i, ""))[0]

    def source(self, i):
        return self.pieces.get(i, (i, ""))[1]

    def choose(self, apart, counts):
        """The pieces already set apart that are still there; more, up to the
        number wanted, only from what the voice hasn't learned yet. counts:
        the pieces each recording had when these were set apart."""
        by_mark = {}
        for i in self.usable:
            by_mark.setdefault(self.mark(i), i)
        distinct = list(by_mark.values())
        now = self.count(self.pieces)
        by_place = {(self.source(i), i.split("_")[-1]): i for i in distinct if self.source(i)}
        held = []
        for mark, source, place in apart:
            i = by_mark.get(mark)
            if i is None and source in now and now[source] == counts.get(source):
                # Cut into another number of pieces, the same position would
                # be another piece, already learned.
                i = by_place.get((source, place))
            if i and i not in held:
                held.append(i)
        n = len(distinct)
        # With recordings taken away, at least half of what's left is to learn.
        held = held[: n // 2]
        missing = min(8, max(2, n // 20)) - len(held)
        if n < 10 or missing <= 0:
            return sorted(held)
        new = [
            i for i in distinct
            if i not in held and self.mark(i) not in self.seen and not (self.source(i) and self.source(i) in self.sources)
        ]
        draw = random.Random(1234)
        if len(new) + len(held) < n:
            # Few new pieces: most of them must be learned, not set apart.
            missing = min(missing, len(new) // 5)
        held += draw.sample(new, min(missing, len(new)))
        if not held:
            # Nothing new to draw from: pieces already learned, better than no measure.
            held = draw.sample(distinct, min(8, max(2, n // 20)))
        return sorted(held)

    def state(self):
        """To write once the training starts: from then on these pieces are learned."""
        learned = [i for i in self.usable if i not in self.out]
        return {
            "dati": self.current,
            "quanti": self.count(self.pieces),
            "da": self.since,
            "visti": sorted(self.seen | {self.mark(i) for i in learned}),
            "origini": sorted(self.sources | {self.source(i) for i in learned if self.source(i)}),
            "tenuti": [self.who(self.pieces, i) if i in self.pieces else (i, "", "") for i in self.held],
        }


def known_score(kept_at, record, story, story_measure, measure):
    """The distance of the best voice kept, made at epoch kept_at, if it was
    measured on the pieces set apart now; None if it must be measured again."""
    value = None
    if record:
        if record.get("epoca") == kept_at and record.get("misura") == measure:
            value = record.get("distanza")
    elif story_measure == measure:
        for h in story.get("storia", []):
            if h[0] == kept_at:
                value = h[1]
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


# --- Quando fermarsi -------------------------------------------------------------

class Judge:
    """Some pieces never used to learn: at intervals the voice remakes them
    through the same road the live conversion takes (no posterior encoder),
    and the distance from the real voice says whether it still improves.
    Once it stops improving the training is only learning the pieces by
    heart (overtraining), so it can stop. Also writes what it hears in
    ascolto/, to compare the epochs by ear, and fits the curve of the
    distance to estimate the epoch where it flattens."""

    def __init__(self, exp, plan, story, epochs, start, auto, every, patience):
        self.dir = os.path.join(exp, "ascolto")
        os.makedirs(self.dir, exist_ok=True)
        self.file = os.path.join(self.dir, "storia.json")
        self.held = held = plan.held
        self.out = plan.out
        self.measure = plan.measure
        same = plan.story_measure == plan.measure
        self.history = [tuple(h) for h in story.get("storia", []) if h[0] < start] if same else []
        self.epochs = epochs
        self.start = start
        self.auto = auto and bool(held)
        self.every = every if every > 0 else max(2, min(10, round(epochs / 50)))
        self.patience = patience if patience > 0 else max(30, round(epochs * 0.12))
        # The best voice kept in pesi/, (epoch, distance). After a crash it can
        # come from epochs now undone, so it isn't looked for in the history.
        self.best = None
        self.batches = None

    def train_ids(self, ids):
        return [i for i in ids if i not in self.out]

    def due(self, epoch):
        return bool(self.held) and (epoch % self.every == 0 or epoch == self.start)

    def prepare(self, data, dev):
        items = []
        for n, i in enumerate(data.ids):
            if i in self.held:
                p, pi, pf, s, w = data[n]
                items.append((p.to(dev), pi.to(dev), pf.to(dev), w))
        self.items = items

    @torch.no_grad()
    def score(self, net_g, d, dev, epoch):
        net_g.eval()
        try:
            return self._score(net_g, d, dev, epoch)
        finally:
            net_g.train()

    def remeasure(self, net_g, path, d, dev):
        """The distance of a voice already saved, on the pieces set apart
        now. The network gets its own weights back."""
        weights = torch.load(path, map_location="cpu", weights_only=True)["weight"]
        own = {k: v.detach().cpu().clone() for k, v in net_g.state_dict().items()}
        net_g.eval()
        try:
            result = net_g.load_state_dict(weights, strict=False)
            if result.unexpected_keys or any("enc_q" not in k for k in result.missing_keys):
                raise ValueError("non è una voce di questo tipo")
            return self._distance(net_g, d, dev)[0]
        finally:
            net_g.load_state_dict(own)
            net_g.train()

    @torch.no_grad()
    def _distance(self, net_g, d, dev):
        total, first = 0.0, None
        devices = [dev] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(1234)
            for k, (p, pi, pf, w) in enumerate(self.items):
                n = p.shape[0]
                sid = torch.zeros(1, dtype=torch.long, device=dev)
                lengths = torch.tensor([n], dtype=torch.long, device=dev)
                out = net_g.infer(p[None], lengths, pi[None], pf[None], sid)[0][0, 0].float()
                real = w.to(dev).float()
                m = min(out.shape[0], real.shape[0])
                mels = [
                    mel_spectrogram_torch(
                        x[None, :m], d["filter_length"], d["n_mel_channels"], d["sampling_rate"],
                        d["hop_length"], d["win_length"], d["mel_fmin"], d["mel_fmax"],
                    )
                    for x in (out, real)
                ]
                total += float(torch.mean(torch.abs(mels[0] - mels[1])))
                if k == 0:
                    first = (out[:m].cpu(), real[:m].cpu())
                del out, real, mels
        return total / max(1, len(self.items)), first

    def _score(self, net_g, d, dev, epoch):
        value, first = self._distance(net_g, d, dev)
        if first is not None:
            sr = d["sampling_rate"]
            self.write(os.path.join(self.dir, "e%04d.wav" % epoch), first[0], sr)
            original = os.path.join(self.dir, "originale.wav")
            if not os.path.exists(original):
                self.write(original, first[1], sr)
        # A distance that isn't a number would win or lose every comparison.
        better = math.isfinite(value) and (self.best is None or value < self.best[1])
        if math.isfinite(value):
            self.history.append((epoch, value))
        if better:
            self.best = (epoch, value)
        self.save()
        return value, better

    def significant_best(self):
        """The last epoch that improved on everything before it by at least
        1%: smaller gains are noise of the adversarial training."""
        mark, when = None, None
        for e, v in self.history:
            if mark is None or v < mark * 0.99:
                mark, when = v, e
        return when

    def should_stop(self, epoch):
        if not self.auto or len(self.history) < 4:
            return False
        when = self.significant_best() or 0
        return epoch - max(when, self.start - 1) >= self.patience

    def estimate(self):
        """Fits distance = a + b·epoch^-p (training curves flatten slowly,
        not exponentially) and gives the first epoch after which the next
        `patience` epochs would gain under 1%."""
        h = [x for x in self.history if x[0] > 1] if len(self.history) > 6 else self.history
        if len(h) < 5:
            return None
        e = np.array([x[0] for x in h], dtype=np.float64)
        v = np.array([x[1] for x in h], dtype=np.float64)
        best = None
        for p in np.geomspace(0.05, 3.0, 150):
            basis = np.stack([np.ones_like(e), e ** -p], 1)
            coef, *_ = np.linalg.lstsq(basis, v, rcond=None)
            if coef[1] <= 0 or coef[0] < 0:
                continue
            err = float(np.sum((basis @ coef - v) ** 2))
            if best is None or err < best[0]:
                best = (err, coef[0], coef[1], p)
        if best is None:
            return None
        _, a, b, p = best
        f = lambda x: a + b * x ** -p
        for x in range(1, 5001):
            if f(x) - f(x + self.patience) < 0.01 * f(x):
                return x
        return 5000

    def save(self):
        try:
            write_json(self.file, {"pezzi": self.held, "storia": self.history, "misura": self.measure})
        except OSError:
            pass

    @staticmethod
    def write(path, audio, sr):
        pcm = (audio.clamp(-1, 1).numpy() * 32767).astype("<i2")
        with wave.open(path, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sr)
            f.writeframes(pcm.tobytes())


# --- Dati -------------------------------------------------------------------

class Pieces(Dataset):
    def __init__(self, exp, ids, data):
        self.exp, self.ids, self.d = exp, ids, data

    def __len__(self):
        return len(self.ids)

    def path(self, folder, i, ext=".npy"):
        return os.path.join(self.exp, folder, i + ext)

    def spec(self, i, wav):
        path = self.path("5_spec", i, ".pt")
        if os.path.exists(path):
            try:
                return torch.load(path, map_location="cpu", weights_only=True)
            except Exception:
                pass
        d = self.d
        spec = spectrogram_torch(
            wav.unsqueeze(0), d["filter_length"], d["sampling_rate"], d["hop_length"], d["win_length"]
        ).squeeze(0)
        torch.save(spec, path)
        return spec

    def __getitem__(self, n):
        i = self.ids[n]
        wav = torch.from_numpy(np.load(self.path("0_gt", i)).astype(np.float32))
        phone = np.repeat(np.load(self.path("2_feat", i)).astype(np.float32), 2, axis=0)
        pitch = np.load(self.path("3_f0", i)).astype(np.int64)
        pitchf = np.load(self.path("4_f0nsf", i)).astype(np.float32)
        spec = self.spec(i, wav)
        n = min(phone.shape[0], pitch.shape[0], pitchf.shape[0], spec.shape[-1], 900)
        hop = self.d["hop_length"]
        return (
            torch.from_numpy(phone[:n]),
            torch.from_numpy(pitch[:n]),
            torch.from_numpy(pitchf[:n]),
            spec[:, :n],
            wav[: n * hop],
        )


# --- Velocità -----------------------------------------------------------------

def fast_slice(x, ids_str, segment_size=4):
    """commons.slice_segments in one gather instead of a loop per item."""
    idx = ids_str.to(x.device).long()[:, None] + torch.arange(segment_size, device=x.device)[None, :]
    return torch.gather(x, 2, idx[:, None, :].expand(-1, x.size(1), -1))


def fast_slice2(x, ids_str, segment_size=4):
    idx = ids_str.to(x.device).long()[:, None] + torch.arange(segment_size, device=x.device)[None, :]
    return torch.gather(x, 1, idx)


commons.slice_segments = fast_slice
commons.slice_segments2 = fast_slice2


def ram_free():
    """Bytes of RAM free now, or None when it can't be read."""
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64), ("avail", ctypes.c_uint64),
                ("total_page", ctypes.c_uint64), ("avail_page", ctypes.c_uint64),
                ("total_virtual", ctypes.c_uint64), ("avail_virtual", ctypes.c_uint64),
                ("avail_extended", ctypes.c_uint64),
            ]
        try:
            s = Status()
            s.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
                return s.avail
        except Exception:
            pass
        return None
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


class Stopped(Exception):
    """The STOP file came while the pieces were loading."""


class Resident:
    """Every piece at once, padded to one length, on the graphics card when
    it fits, else in RAM: a batch is then an index, no file read per step.
    When even the RAM can't hold them (hours of voice), each batch is read
    from the files instead, padded the same way."""

    TENSORS = ("phone", "pitch", "pitchf", "spec", "wav", "lengths")

    def __init__(self, data, dev, budget, stop_file=None):
        count = len(data)
        hop = data.d["hop_length"]
        # Sizes first, from the file headers: the buffers are then filled
        # piece by piece, never holding the pieces twice.
        frames, dim = 1, 1
        for k, i in enumerate(data.ids):
            if stop_file and k % 50 == 0 and os.path.exists(stop_file):
                raise Stopped()
            feat = np.load(data.path("2_feat", i), mmap_mode="r")
            pitch = np.load(data.path("3_f0", i), mmap_mode="r")
            pitchf = np.load(data.path("4_f0nsf", i), mmap_mode="r")
            gt = np.load(data.path("0_gt", i), mmap_mode="r")
            dim = feat.shape[1]
            n = min(feat.shape[0] * 2, pitch.shape[0], pitchf.shape[0], gt.shape[0] // hop + 1, 900)
            frames = max(frames, n)
        bins = data.d["filter_length"] // 2 + 1
        self.dev = dev
        self.count = count
        self.frames, self.hop, self.dim, self.bins = frames, hop, dim, bins
        # Bytes per piece: phone half, pitch long, pitchf, spec and wav float, length long.
        size = count * (frames * (dim * 2 + 8 + 4 + bins * 4 + hop * 4) + 8)
        self.mb = size / 1e6
        self.on_card = False
        free = ram_free()
        fits_card = dev.type == "cuda" and size < budget
        self.on_disk = not fits_card and free is not None and size > free * 0.4
        if self.on_disk:
            self.data = data
            return
        bufs = self.empty(count)
        for k in range(count):
            if stop_file and k % 50 == 0 and os.path.exists(stop_file):
                raise Stopped()
            self.put(bufs, k, data[k])
        for t in self.TENSORS:
            setattr(self, t, bufs[t])
        # Not pinned when it stays in RAM: a batch is gathered with
        # index_select into a new tensor anyway, so pinning buys nothing.
        self.on_card = fits_card
        if self.on_card:
            try:
                for t in self.TENSORS:
                    setattr(self, t, getattr(self, t).to(dev))
            except Exception:
                # Out of memory on the card: the data stays in RAM.
                self.on_card = False
                for t in self.TENSORS:
                    setattr(self, t, getattr(self, t).cpu())
                torch.cuda.empty_cache()

    def empty(self, count):
        frames, hop = self.frames, self.hop
        return {
            "phone": torch.zeros(count, frames, self.dim, dtype=torch.float16),
            "pitch": torch.zeros(count, frames, dtype=torch.long),
            "pitchf": torch.zeros(count, frames),
            "spec": torch.zeros(count, self.bins, frames),
            "wav": torch.zeros(count, 1, frames * hop),
            "lengths": torch.zeros(count, dtype=torch.long),
        }

    def put(self, bufs, k, item):
        p, pi, pf, s, w = item
        n = min(s.shape[1], self.frames)
        w = w[: n * self.hop]
        bufs["phone"][k, :n] = p[:n].half()
        bufs["pitch"][k, :n] = pi[:n]
        bufs["pitchf"][k, :n] = pf[:n]
        bufs["spec"][k, :, :n] = s[:, :n]
        bufs["wav"][k, 0, : w.shape[0]] = w
        bufs["lengths"][k] = n

    def order(self, batch, drop_last):
        """The pieces of each step, shuffled: the batch itself is gathered
        by take(), inside the step, so that running out of memory there is
        caught like any other step's."""
        order = torch.randperm(self.count)
        steps = self.count // batch if drop_last else -(-self.count // batch)
        for s in range(steps):
            yield order[s * batch : (s + 1) * batch]

    def take(self, idx):
        if self.on_disk:
            bufs = self.empty(len(idx))
            for j, k in enumerate(idx.tolist()):
                self.put(bufs, j, self.data[k])
            get = lambda t: bufs[t].to(self.dev)
        else:
            if self.on_card:
                idx = idx.to(self.dev)
            get = lambda t: getattr(self, t).index_select(0, idx).to(self.dev, non_blocking=True)
        lengths = get("lengths")
        return (
            get("phone").float(),
            lengths,
            get("pitch"),
            get("pitchf"),
            get("spec"),
            lengths,
            get("wav"),
            torch.zeros(len(idx), dtype=torch.long, device=self.dev),
        )


# --- Salvataggi ---------------------------------------------------------------

def write_full(model, optim, scaler, epoch, path):
    with patiently(open, path, "wb") as f:
        torch.save(
            {"model": model.state_dict(), "optimizer": optim.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch},
            f,
        )
        f.flush()
        os.fsync(f.fileno())


class Checkpoints:
    """The full checkpoints, G and D of the same epoch, and the pair before
    them: whatever moment a crash comes, one pair is whole."""

    def __init__(self, exp):
        self.latest = [os.path.join(exp, n + "_latest.pth") for n in "GD"]
        self.before = [os.path.join(exp, n + "_prima.pth") for n in "GD"]
        # The files known to be whole: only those may replace the pair before.
        self.good = set()

    def save(self, write):
        """write(k, path) writes G (k 0) or D (k 1)."""
        tmp = [p + ".tmp" for p in self.latest]
        for k in (0, 1):
            write(k, tmp[k])
        for k in (0, 1):
            if self.latest[k] in self.good:
                patiently(os.replace, self.latest[k], self.before[k])
        for k in (0, 1):
            patiently(os.replace, tmp[k], self.latest[k])
        self.good = set(self.latest)

    def load(self, read):
        """The newest pair of one same epoch, or None if nothing was ever
        saved. Never starts again by itself: what can't be read stops here."""
        if not any(os.path.exists(p) for p in self.latest + self.before):
            if not all(os.path.exists(p + ".tmp") for p in self.latest):
                return None
        problems = []

        def attempt(path):
            try:
                c = patiently(read, path)
                int(c["epoch"]), c["model"]
                return c
            except Exception as e:
                text = str(e)
                # Not the file's fault: an older pair would throw away good epochs.
                if isinstance(e, (OSError, MemoryError)) or "not enough memory" in text or is_oom(e):
                    raise Halt(
                        "Non riesco a leggere l'ultimo salvataggio (%s: %s). Non ho cancellato niente: chiudi qualche programma e riprova."
                        % (type(e).__name__, text)
                    )
                problems.append("%s: %s" % (os.path.basename(path), text.split("\n")[0][:200]))
                return None

        if all(os.path.exists(p) for p in self.latest):
            pair = [attempt(p) for p in self.latest]
            if None not in pair and int(pair[0]["epoch"]) == int(pair[1]["epoch"]):
                self.good = set(self.latest)
                return tuple(pair)
            if None not in pair and not any(os.path.exists(p) for p in self.before):
                # The app before kept no pair to go back to: a crash between
                # G and D left them a save apart. Not good as a pair before.
                low = min(int(c["epoch"]) for c in pair)
                say(
                    "info",
                    msg="Attenzione: i due file dell'ultimo salvataggio sono di epoche diverse (%d e %d): riprendo dalla più bassa, la %d."
                    % (int(pair[0]["epoch"]), int(pair[1]["epoch"]), low),
                )
                return tuple({**c, "epoch": low} for c in pair)
            pair = None
        # One file at a time: all of them together may not fit in RAM.
        epochs = []
        for k in (0, 1):
            found = {}
            # A .tmp counts only if the crash came before it took its place.
            first = self.latest[k] if os.path.exists(self.latest[k]) else self.latest[k] + ".tmp"
            for path in (first, self.before[k]):
                c = attempt(path) if os.path.exists(path) else None
                if c is not None:
                    found.setdefault(int(c["epoch"]), path)
                c = None
            epochs.append(found)
        both = set(epochs[0]) & set(epochs[1])
        if not both:
            if not any(os.path.exists(p) for p in self.latest + self.before):
                return None
            raise Halt(
                "I salvataggi dell'addestramento sono rovinati o di epoche diverse (%s): non posso riprendere. "
                "Non ho cancellato niente; per ricominciare scegli «Riparti da zero», quelli di prima vengono messi da parte."
                % ("; ".join(problems) or "G e D non corrispondono")
            )
        paths = [found[max(both)] for found in epochs]
        for k in (0, 1):
            if paths[k].endswith(".tmp"):
                # The save cut halfway, finished now.
                patiently(os.replace, paths[k], self.latest[k])
                paths[k] = self.latest[k]
        self.good = set(paths)
        say("info", msg="Ultimo salvataggio incompleto: riprendo dalla coppia intera dell'epoca %d." % max(both))
        pair = tuple(attempt(p) for p in paths)
        if None in pair:
            raise Halt("Non riesco a rileggere il salvataggio dell'epoca %d: riprova." % max(both))
        return pair


def voice_epoch(path):
    """The epoch a saved voice was made at, None if it can't be read."""
    try:
        info = torch.load(path, map_location="cpu", weights_only=True).get("info", "")
        return int(str(info).replace("epoch", ""))
    except Exception:
        return None


def save_small(net_g, cfg, sr_tag, version, epoch, path):
    d, m, tr = cfg["data"], cfg["model"], cfg["train"]
    weights = OrderedDict()
    for k, v in net_g.state_dict().items():
        if "enc_q" in k:
            continue
        weights[k] = v.detach().half().cpu()
    opt = OrderedDict()
    opt["weight"] = weights
    opt["config"] = [
        d["filter_length"] // 2 + 1,
        tr["segment_size"] // d["hop_length"],
        m["inter_channels"],
        m["hidden_channels"],
        m["filter_channels"],
        m["n_heads"],
        m["n_layers"],
        m["kernel_size"],
        m["p_dropout"],
        m["resblock"],
        m["resblock_kernel_sizes"],
        m["resblock_dilation_sizes"],
        m["upsample_rates"],
        m["upsample_initial_channel"],
        m["upsample_kernel_sizes"],
        m["spk_embed_dim"],
        m["gin_channels"],
        d["sampling_rate"],
    ]
    opt["info"] = "%depoch" % epoch
    opt["sr"] = sr_tag
    opt["f0"] = 1
    opt["version"] = version
    replace_whole(path, lambda f: torch.save(opt, f))


# --- Addestramento -------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", default="v2", choices=["v1", "v2"])
    ap.add_argument("--sr", default="40k", choices=["32k", "40k", "48k"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--g", required=True)
    ap.add_argument("--d", required=True)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--modo", type=int, default=1)
    ap.add_argument("--auto-stop", type=int, default=1)
    ap.add_argument("--prova-ogni", type=int, default=0)
    ap.add_argument("--pazienza", type=int, default=0)
    ap.add_argument("--base", default="RVC")
    args = ap.parse_args()
    asked = args.epochs = max(1, args.epochs)

    cfg = load_config(args.version, args.sr)
    d, m, tr = cfg["data"], cfg["model"], cfg["train"]
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda:0" if cuda else "cpu")
    if cuda:
        torch.backends.cudnn.benchmark = os.environ.get("CV_BENCHMARK") == "1"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(tr["seed"])
    random.seed(tr["seed"])
    if not cuda and os.environ.get("CV_NVIDIA") == "1":
        # The app sees an NVIDIA card: on the processor it would take days.
        say("errore", msg="PyTorch non vede la scheda video NVIDIA: aggiorna i driver NVIDIA e poi «Reinstalla l'ambiente».")
        return 4
    if cuda:
        say("info", msg="Scheda video: %s" % torch.cuda.get_device_name(0))
    else:
        say("info", msg="Nessuna scheda NVIDIA trovata da PyTorch: addestro sul processore, molto più lento.")

    manners = Manners(args.exp, args.modo, cuda, os.path.join(args.exp, "STOP"))
    hop = d["hop_length"]
    seg_frames = tr["segment_size"] // hop
    ids = []
    for path in sorted(glob.glob(os.path.join(args.exp, "2_feat", "*.npy"))):
        i = os.path.splitext(os.path.basename(path))[0]
        gt = os.path.join(args.exp, "0_gt", i + ".npy")
        if not all(os.path.exists(os.path.join(args.exp, f, i + ".npy")) for f in ("0_gt", "3_f0", "4_f0nsf")):
            continue
        if np.load(gt, mmap_mode="r").shape[0] // hop > seg_frames + 1:
            ids.append(i)
    if not ids:
        say("errore", msg="Nessun pezzo audio abbastanza lungo da cui imparare.")
        return 2
    os.makedirs(os.path.join(args.exp, "5_spec"), exist_ok=True)
    checkpoints = Checkpoints(args.exp)
    weights_dir = os.path.join(args.exp, "pesi")
    chosen = os.path.join(weights_dir, "%s_migliore.pth" % args.name)
    chosen_score = os.path.join(weights_dir, "%s_migliore.json" % args.name)
    final = os.path.join(args.voices, args.name + ".pth")
    state_file = os.path.join(args.exp, "stato.json")
    before_file = os.path.join(args.exp, "pezzi-prima.txt")
    if args.fresh and any(os.path.exists(p) for p in checkpoints.latest + checkpoints.before + [chosen, state_file]):
        # The app moves the old run away before a fresh start: nothing of it
        # may come back later, and nothing of it is deleted here.
        raise Halt("L'addestramento di prima è ancora in %s: spostalo e riprova. Non ho cancellato niente." % args.exp)
    # The checkpoints are read once, here: the starting epoch goes to the
    # judge too, the weights to the networks once they exist.
    resume = None if args.fresh else checkpoints.load(torch_load)
    start = int(resume[0]["epoch"]) + 1 if resume is not None else 1
    story = read_json(os.path.join(args.exp, "ascolto", "storia.json"))
    plan = Plan(
        ids,
        read_manifest(os.path.join(args.exp, "pezzi.txt")),
        read_manifest(before_file),
        read_json(state_file),
        story,
        start - 1,
    )
    # New recordings: the epochs asked for come after those already done.
    args.epochs = plan.since + asked
    if plan.changed:
        say("info", msg="Le registrazioni sono cambiate: aggiungo %d epoche alle %d già fatte." % (asked, start - 1))
    judge = Judge(args.exp, plan, story, asked, start, args.auto_stop == 1, args.prova_ogni, args.pazienza)

    def put_voice(net_g, epoch):
        """The voice in use is the one that came closest on the pieces set
        apart, not merely the last: past that point it was learning them by
        heart. At every save, so a crash doesn't leave a worse one. Gives
        the epoch of the voice now in `final`."""
        if judge.best is not None and os.path.exists(chosen):
            copy_whole(chosen, final)
            return judge.best[0]
        save_small(net_g, cfg, args.sr, args.version, epoch, final)
        return epoch

    if start > args.epochs:
        # Nothing left to learn: no pieces loaded, the card not touched. The
        # voice stays as it is, unless a crash kept the best out of it.
        say("info", msg="Già addestrato fino all'epoca %d." % (start - 1))
        kept_at = voice_epoch(chosen) if judge.held else None
        if kept_at is not None:
            copy_whole(chosen, final)
        elif not os.path.exists(final):
            Net = SynthesizerTrnMs768NSFsid if args.version == "v2" else SynthesizerTrnMs256NSFsid
            net_g = Net(d["filter_length"] // 2 + 1, seg_frames, **m, is_half=False, sr=d["sampling_rate"])
            net_g.load_state_dict(resume[0]["model"])
            save_small(net_g, cfg, args.sr, args.version, start - 1, final)
            kept_at = start - 1
        else:
            kept_at = voice_epoch(final)
        say("fine", epoca=start - 1 if kept_at is None else kept_at, file=final)
        return 0
    all_ids = ids
    data = Pieces(args.exp, all_ids, d)
    t0 = time.time()
    for k, i in enumerate(ids):
        if not os.path.exists(data.path("5_spec", i, ".pt")):
            data.spec(i, torch.from_numpy(np.load(data.path("0_gt", i)).astype(np.float32)))
        if k % 20 == 0 or k == len(ids) - 1:
            say("spettri", fatti=k + 1, di=len(ids))
        if os.path.exists(os.path.join(args.exp, "STOP")):
            patiently(os.remove, os.path.join(args.exp, "STOP"))
            say("fermato", epoca=0, file="")
            return 0
    say("info", msg="%d pezzi pronti (%.1f s per gli spettrogrammi)" % (len(ids), time.time() - t0))
    if judge.held:
        say(
            "info",
            msg="%d pezzi tenuti da parte per misurare i progressi: prova ogni %d epoche%s."
            % (len(judge.held), judge.every,
               ", e mi fermo da solo se per %d epoche la voce non migliora più" % judge.patience if judge.auto else ""),
        )
    else:
        say("info", msg="Troppo poca voce per tenerne da parte: niente misura dei progressi né arresto automatico.")
    judge.prepare(data, dev)
    ids = judge.train_ids(all_ids)
    data = Pieces(args.exp, ids, d)

    batch = max(1, min(args.batch, len(ids)))
    batch_full = batch
    clean_epochs = 0
    drop_last = len(ids) >= batch * 2
    budget = 0
    if cuda:
        free, total = torch.cuda.mem_get_info()
        budget = min(free * 0.25, total * 0.2, total * MODES[manners.mode][3] * 0.2)
    try:
        resident = Resident(data, dev, budget, os.path.join(args.exp, "STOP"))
    except Stopped:
        patiently(os.remove, os.path.join(args.exp, "STOP"))
        say("fermato", epoca=0, file="")
        return 0
    if resident.on_disk:
        say("info", msg="Dati troppo grandi per la RAM (%.0f MB): li leggo dal disco a ogni passo, più lento." % resident.mb)
    else:
        say("info", msg="Dati in memoria: %.0f MB %s" % (resident.mb, "sulla scheda video" if resident.on_card else "in RAM"))

    Net = SynthesizerTrnMs768NSFsid if args.version == "v2" else SynthesizerTrnMs256NSFsid
    net_g = Net(d["filter_length"] // 2 + 1, seg_frames, **m, is_half=False, sr=d["sampling_rate"]).to(dev)
    Disc = MultiPeriodDiscriminatorV2 if args.version == "v2" else MultiPeriodDiscriminator
    net_d = Disc(m["use_spectral_norm"]).to(dev)
    lr0 = tr["learning_rate"]
    def adamw(params):
        try:
            return torch.optim.AdamW(params, lr0, betas=tr["betas"], eps=tr["eps"], fused=cuda)
        except (TypeError, RuntimeError):
            return torch.optim.AdamW(params, lr0, betas=tr["betas"], eps=tr["eps"])

    optim_g = adamw(net_g.parameters())
    optim_d = adamw(net_d.parameters())
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=cuda)

    resumed = resume is not None
    if resumed:
        cg, cd = resume
        resume = None
        net_g.load_state_dict(cg["model"])
        net_d.load_state_dict(cd["model"])
        try:
            optim_g.load_state_dict(cg["optimizer"])
            optim_d.load_state_dict(cd["optimizer"])
            if "scaler" in cg:
                scaler.load_state_dict(cg["scaler"])
        except Exception as e:
            say("info", msg="Ottimizzatori ripartiti da zero: %s" % e)
        del cg, cd
        say("info", msg="Riprendo dall'epoca %d." % start)
    else:
        for net, path, what in ((net_g, args.g, "G"), (net_d, args.d, "D")):
            # Downloaded files: weights only, never code from the file.
            sd = torch.load(path, map_location="cpu", weights_only=True)
            sd = sd.get("model", sd)
            result = net.load_state_dict(sd, strict=False)
            if result.missing_keys:
                say("info", msg="Pre-addestrato %s: %d pesi mancanti" % (what, len(result.missing_keys)))
        say("info", msg="Parto dai modelli pre-addestrati: %s." % args.base)
    os.makedirs(weights_dir, exist_ok=True)
    if judge.items:
        if resumed and not os.path.exists(chosen) and os.path.exists(final):
            # No best voice set aside: the one in use is the one to beat.
            copy_whole(final, chosen)
        kept_at = voice_epoch(chosen)
        if kept_at is not None:
            value = known_score(kept_at, read_json(chosen_score), story, plan.story_measure, plan.measure)
            if value is None:
                say("info", msg="Rimisuro la voce migliore tenuta finora (epoca %d)." % kept_at)
                try:
                    value = judge.remeasure(net_g, chosen, d, dev)
                except Exception as e:
                    if is_oom(e):
                        raise
                    say("info", msg="Non riesco a misurarla: %s" % e)
            if value is not None and math.isfinite(value):
                judge.best = (kept_at, value)
                write_json(chosen_score, {"epoca": kept_at, "distanza": value, "misura": judge.measure})
        if judge.best is None and os.path.exists(chosen):
            # Not to be compared: out of the way of the next best, not deleted.
            patiently(os.replace, chosen, os.path.join(weights_dir, "%s_migliore-prima-%d.pth" % (args.name, int(time.time()))))
    # From here on the voice learns from these pieces.
    write_json(state_file, plan.state())
    if os.path.exists(before_file):
        patiently(os.remove, before_file)
    for optim in (optim_g, optim_d):
        for group in optim.param_groups:
            group["lr"] = lr0 * tr["lr_decay"] ** (start - 1)
            group["initial_lr"] = group["lr"]
    sched_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=tr["lr_decay"])
    sched_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=tr["lr_decay"])

    stop_file = os.path.join(args.exp, "STOP")
    steps = resident.count // batch if drop_last else -(-resident.count // batch)
    say("via", epoca=start, epoche=args.epochs, passi=steps, batch=batch, pezzi=len(ids))
    net_g.train()
    net_d.train()
    epoch = start
    stopped = False
    while epoch <= args.epochs:
        t_epoch = time.time()
        shrunk = False
        if cuda:
            # The memory shown at the end of the epoch is this epoch's peak.
            torch.cuda.reset_peak_memory_stats()
        # The losses add up on the card: reading them each step would make
        # the processor wait for the card every time.
        sums = torch.zeros(5, device=dev)
        last_say = 0.0
        done = 0
        for step, idx in enumerate(resident.order(batch, drop_last)):
          try:
            step_started = time.time()
            phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, sid = resident.take(idx)
            with torch.amp.autocast("cuda", enabled=cuda):
                y_hat, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(
                    phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid
                )
                mel = spec_to_mel_torch(spec, d["filter_length"], d["n_mel_channels"], d["sampling_rate"], d["mel_fmin"], d["mel_fmax"])
                y_mel = commons.slice_segments(mel, ids_slice, seg_frames)
                with torch.amp.autocast("cuda", enabled=False):
                    y_hat_mel = mel_spectrogram_torch(
                        y_hat.float().squeeze(1), d["filter_length"], d["n_mel_channels"], d["sampling_rate"],
                        hop, d["win_length"], d["mel_fmin"], d["mel_fmax"],
                    )
                wave = commons.slice_segments(wave, ids_slice * hop, tr["segment_size"])
                y_d_hat_r, y_d_hat_g, _, _ = net_d(wave, y_hat.detach())
                with torch.amp.autocast("cuda", enabled=False):
                    loss_disc = discriminator_loss(y_d_hat_r, y_d_hat_g)
            optim_d.zero_grad(set_to_none=True)
            scaler.scale(loss_disc).backward()
            scaler.step(optim_d)

            with torch.amp.autocast("cuda", enabled=cuda):
                y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(wave, y_hat)
                with torch.amp.autocast("cuda", enabled=False):
                    loss_mel = F.l1_loss(y_mel.float(), y_hat_mel) * tr["c_mel"]
                    loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * tr["c_kl"]
                    loss_fm = feature_loss(fmap_r, fmap_g)
                    loss_gen = generator_loss(y_d_hat_g)
                    loss_all = loss_gen + loss_fm + loss_mel + loss_kl
            optim_g.zero_grad(set_to_none=True)
            scaler.scale(loss_all).backward()
            scaler.step(optim_g)
            scaler.update()

            done += 1
            values = torch.stack([loss_mel, loss_kl, loss_fm, loss_gen, loss_disc]).detach().float()
            sums += torch.where(torch.isfinite(values), values, torch.zeros_like(values))
            now = time.time()
            if now - last_say > 1.0:
                last_say = now
                say("passo", epoca=epoch, epoche=args.epochs, passo=step + 1, passi=steps, mel=float(loss_mel.detach()))
            # This step's tensors go before the next batch comes in, or
            # the card holds two steps at once.
            phone = phone_lengths = pitch = pitchf = spec = spec_lengths = wave = sid = None
            y_hat = ids_slice = x_mask = z_mask = z = z_p = m_p = logs_p = m_q = logs_q = None
            mel = y_mel = y_hat_mel = y_d_hat_r = y_d_hat_g = fmap_r = fmap_g = None
            loss_disc = loss_mel = loss_kl = loss_fm = loss_gen = loss_all = values = None
          except Exception as e:
            if not is_oom(e) or batch <= 1:
                raise
            shrunk = True
            break
          manners.after_step(step_started)
          if os.path.exists(stop_file):
              stopped = True
              break
        if shrunk:
            # The card's memory ran out (other programs use it too): half
            # the batch and do this epoch again, rather than stop. Done
            # out of the except block, whose traceback still held the
            # failed step's tensors.
            optim_g.zero_grad(set_to_none=True)
            optim_d.zero_grad(set_to_none=True)
            idx = None
            phone = phone_lengths = pitch = pitchf = spec = spec_lengths = wave = sid = None
            y_hat = ids_slice = x_mask = z_mask = z = z_p = m_p = logs_p = m_q = logs_q = None
            mel = y_mel = y_hat_mel = y_d_hat_r = y_d_hat_g = fmap_r = fmap_g = None
            loss_disc = loss_mel = loss_kl = loss_fm = loss_gen = loss_all = values = None
            if cuda:
                torch.cuda.empty_cache()
            # A step cut halfway leaves the scaler mid-step: a new one, same scale.
            try:
                scaler = torch.amp.GradScaler("cuda", init_scale=scaler.get_scale(), enabled=cuda)
            except (AttributeError, TypeError):
                scaler = torch.cuda.amp.GradScaler(init_scale=scaler.get_scale(), enabled=cuda)
            batch = max(1, batch // 2)
            drop_last = len(ids) >= batch * 2
            steps = resident.count // batch if drop_last else -(-resident.count // batch)
            say("info", msg="Memoria della scheda finita: continuo con batch %d." % batch)
            clean_epochs = 0
            continue
        if batch < batch_full and not stopped:
            # A shortage can be passing (another program closed): after a
            # while without one the batch grows back, a step at a time.
            clean_epochs += 1
            if clean_epochs >= 20:
                clean_epochs = 0
                batch = min(batch_full, batch * 2)
                drop_last = len(ids) >= batch * 2
                steps = resident.count // batch if drop_last else -(-resident.count // batch)
                say("info", msg="Memoria della scheda di nuovo libera da 20 epoche: riprovo con batch %d." % batch)
        sched_g.step()
        sched_d.step()
        avg = dict(zip(("mel", "kl", "fm", "gen", "disc"), (v / max(1, done) for v in sums.tolist())))
        mem = torch.cuda.max_memory_reserved() / 2**30 if cuda else 0.0
        say("epoca", epoca=epoch, epoche=args.epochs, secondi=time.time() - t_epoch, memoria=mem, **avg)
        last = epoch == args.epochs
        auto_stopped = False
        scored = None
        failed = False
        if not stopped and os.path.exists(stop_file):
            # Asked at the end of the epoch: saved now, without the trial.
            stopped = True
        if not stopped and judge.items and (judge.due(epoch) or last):
            try:
                scored = judge.score(net_g, d, dev, epoch)
            except Exception as e:
                if not is_oom(e):
                    raise
                failed = True
            if failed:
                # Out of the except block, whose traceback held the trial's tensors.
                if cuda:
                    torch.cuda.empty_cache()
                say("info", msg="Memoria della scheda finita durante la prova dell'epoca %d: la salto e continuo." % epoch)
        if scored is not None:
            value, better = scored
            if better:
                # The old score goes first: a crash in between leaves a voice
                # to measure again, never one with another's score.
                if os.path.exists(chosen_score):
                    patiently(os.remove, chosen_score)
                save_small(net_g, cfg, args.sr, args.version, epoch, chosen)
                write_json(chosen_score, {"epoca": epoch, "distanza": value, "misura": judge.measure})
            say("prova", epoca=epoch, distanza=value, migliore=judge.best[0] if judge.best else 0, stima=judge.estimate() or 0, ascolto=os.path.join(judge.dir, "e%04d.wav" % epoch))
            if judge.should_stop(epoch) and not last:
                auto_stopped = True
                stopped = True
                say("auto", epoca=epoch, migliore=judge.best[0] if judge.best else 0, significativa=judge.significant_best() or 0)
        if stopped or last or epoch % max(1, args.save_every) == 0:
            # A stopped epoch counts as done only if it finished.
            kept = epoch if not stopped or auto_stopped or done == steps else epoch - 1
            nets = ((net_g, optim_g), (net_d, optim_d))
            checkpoints.save(lambda k, path: write_full(*nets[k], scaler, kept, path))
            in_use = put_voice(net_g, epoch)
            snapshot = os.path.join(weights_dir, "%s_e%d.pth" % (args.name, epoch))
            save_small(net_g, cfg, args.sr, args.version, epoch, snapshot)
            say("salvato", epoca=epoch, voce=in_use, file=final, copia=snapshot)
        if stopped:
            break
        epoch += 1
    # The last epoch done was saved, whatever ended the loop.
    if in_use != epoch:
        say("scelta", epoca=in_use, ultima=epoch, file=final)
    if stopped and not auto_stopped:
        try:
            os.remove(stop_file)
        except OSError:
            pass
        say("fermato", epoca=in_use, file=final)
    else:
        say("fine", epoca=in_use, file=final)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Halt as e:
        say("errore", msg=str(e))
        sys.exit(5)
    except Exception as e:
        if is_oom(e):
            say("errore", msg="Memoria della scheda video finita: chiudi i programmi che la usano e riparti (riprende da dove era).")
            sys.exit(3)
        traceback.print_exc()
        say("errore", msg="%s: %s" % (type(e).__name__, e))
        sys.exit(1)
