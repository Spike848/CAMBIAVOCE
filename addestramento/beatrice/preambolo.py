# --- Cambiavoce ------------------------------------------------------------------
# Messo davanti all'addestratore di Beatrice (fierce-cats/beatrice-trainer, MIT),
# che resta com'è: l'avanzamento per l'app, quanto PC prende (file MODO), la
# pausa (file PAUSA), il fermo che prima salva (file STOP), e niente UTMOS (un
# modello da 400 MB scaricato solo per dare un voto alle prove).
import ctypes as _cv_ctypes
import json as _cv_json
import os as _cv_os
import sys as _cv_sys
import time as _cv_time

import torch as _cv_torch
import tqdm.auto as _cv_tqdm_auto

_CV_MAIN = __name__ == "__main__"
_CV_EXP = _cv_os.environ.get("CV_EXP", "")
_CV_OUT = _cv_os.environ.get("CV_OUT", "")


def _cv_finite(v):
    """NaN and infinities become null: JSON has no words for them."""
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        return None
    return v


def _cv_say(t, **kw):
    kw["t"] = t
    kw = {k: _cv_finite(v) for k, v in kw.items()}
    print(_cv_json.dumps(kw), flush=True)


def _cv_is_oom(e):
    types = tuple(
        x for x in (getattr(_cv_torch, "OutOfMemoryError", None), getattr(_cv_torch.cuda, "OutOfMemoryError", None))
        if isinstance(x, type)
    )
    if types and isinstance(e, types):
        return True
    text = str(e)
    return "out of memory" in text or "CUBLAS_STATUS_ALLOC_FAILED" in text


_cv_default_hook = _cv_sys.excepthook


def _cv_excepthook(kind, value, tb):
    # The card's memory ran out: said in words the app shows, then the usual
    # traceback for the log.
    try:
        if _cv_is_oom(value):
            _cv_say("errore", msg="Memoria della scheda video finita: abbassa il batch o scegli «Al massimo», "
                    "oppure chiudi i programmi che usano la scheda, e riparti (riprende da dove era).")
    except Exception:
        pass
    _cv_default_hook(kind, value, tb)


if _CV_MAIN:
    _cv_sys.excepthook = _cv_excepthook
    # The app sees an NVIDIA card: on the processor it would take days.
    if _cv_os.environ.get("CV_NVIDIA") == "1" and not _cv_torch.cuda.is_available():
        _cv_say("errore", msg="PyTorch non vede la scheda video NVIDIA: aggiorna i driver NVIDIA e poi «Reinstalla Beatrice».")
        _cv_sys.exit(4)


# Per modalità: priorità del processo, priorità sulla scheda video, pausa dopo
# ogni passo in proporzione al passo, quota della memoria della scheda.
_CV_MODES = {0: (0x20, 2, 0.0, 0.80), 1: (0x4000, 1, 0.15, 0.70), 2: (0x40, 1, 1.0, 0.55)}
_CV_NAMES = {0: "massima velocità", 1: "bilanciata", 2: "leggera"}


class _CvManners:
    def __init__(self):
        self.mode = None
        self.checked = 0.0
        self.last = None
        self.stop_armed = None
        self.set(self.read_mode())

    @staticmethod
    def read_mode():
        try:
            with open(_cv_os.path.join(_CV_EXP, "MODO"), encoding="utf-8") as f:
                return int(f.read().strip() or "1")
        except (OSError, ValueError):
            return 1

    def set(self, mode):
        mode = mode if mode in _CV_MODES else 1
        if mode == self.mode:
            return
        cpu, gpu, _, memory = _CV_MODES[mode]
        note = ""
        if _cv_os.name == "nt":
            try:
                k = _cv_ctypes.windll.kernel32
                k.OpenProcess.restype = _cv_ctypes.c_void_p
                k.SetPriorityClass.argtypes = [_cv_ctypes.c_void_p, _cv_ctypes.c_uint32]
                k.CloseHandle.argtypes = [_cv_ctypes.c_void_p]
                me = k.OpenProcess(0x0200 | 0x1000, False, _cv_os.getpid())
                k.SetPriorityClass(me, cpu)
                f = _cv_ctypes.windll.gdi32.D3DKMTSetProcessSchedulingPriorityClass
                f.argtypes = [_cv_ctypes.c_void_p, _cv_ctypes.c_int]
                f.restype = _cv_ctypes.c_long
                if f(me, gpu) != 0:
                    note = "priorità sulla scheda non accettata"
                k.CloseHandle(me)
            except Exception as e:
                note = "priorità: %s" % e
        if _cv_torch.cuda.is_available():
            if self.mode is not None and _CV_MODES[self.mode][3] > memory:
                _cv_torch.cuda.empty_cache()
            _cv_torch.cuda.set_per_process_memory_fraction(memory)
        # Fewer threads on the processor outside top speed, as train.py does.
        _cv_torch.set_num_threads(max(1, (_cv_os.cpu_count() or 4) // (1 if mode == 0 else 4)))
        self.mode = mode
        _cv_say("modo", modo=mode, nome=_CV_NAMES[mode], note=note)

    def after_step(self):
        now = _cv_time.time()
        if now - self.checked > 2.0:
            self.checked = now
            self.set(self.read_mode())
        ratio = _CV_MODES[self.mode][2]
        if ratio > 0 and self.last is not None:
            if _cv_torch.cuda.is_available():
                _cv_torch.cuda.synchronize()
            _cv_time.sleep(min(2.0, (_cv_time.time() - self.last) * ratio))
        pause = _cv_os.path.join(_CV_EXP, "PAUSA")
        stop = _cv_os.path.join(_CV_EXP, "STOP")
        if _cv_os.path.exists(pause):
            if _cv_torch.cuda.is_available():
                _cv_torch.cuda.synchronize()
                _cv_torch.cuda.empty_cache()
            _cv_say("pausa")
            while _cv_os.path.exists(pause) and not _cv_os.path.exists(stop):
                _cv_time.sleep(0.5)
            _cv_say("ripreso")
        if _cv_os.path.exists(stop):
            # The trainer saves when the step is a multiple of save_interval:
            # 1 makes it save at the end of this step, then out.
            latest = _cv_os.path.join(_CV_OUT, "checkpoint_latest.pt.gz")
            stamp = _cv_os.path.getmtime(latest) if _cv_os.path.exists(latest) else 0.0
            if self.stop_armed is None:
                self.stop_armed = stamp
                h = getattr(_cv_sys.modules.get("__main__"), "h", None)
                if h is not None:
                    try:
                        h["save_interval"] = 1
                    except Exception:
                        setattr(h, "save_interval", 1)
                _cv_say("info", msg="Salvo il punto raggiunto e mi fermo…")
            elif stamp != self.stop_armed:
                _cv_say("fermato")
                _cv_sys.stdout.flush()
                _cv_os._exit(0)
        self.last = _cv_time.time()


_cv_manners = _CvManners() if _CV_MAIN else None

# Once a step, at the scaler's update: the trainer calls it once per step,
# also with AMP off, while an optimizer's step is skipped when the scaler
# finds infinities in its gradients.
_cv_scaler_update = _cv_torch.amp.GradScaler.update


def _cv_update(self, *a, **k):
    r = _cv_scaler_update(self, *a, **k)
    if _cv_manners is not None:
        _cv_manners.after_step()
    return r


_cv_torch.amp.GradScaler.update = _cv_update

_cv_hub_load = _cv_torch.hub.load


class _CvNoMos(_cv_torch.nn.Module):
    def forward(self, wav, sr=16000):
        return _cv_torch.zeros(wav.shape[0], device=wav.device)


def _cv_load(repo, model, *a, **k):
    if "SpeechMOS" in str(repo):
        return _CvNoMos()
    return _cv_hub_load(repo, model, *a, **k)


_cv_torch.hub.load = _cv_load


def _cv_stoppable(iterable):
    # Before the training starts (codebooks, pitch of the test files) there
    # is nothing to save: a stop asked then ends here.
    stop = _cv_os.path.join(_CV_EXP, "STOP")
    for x in iterable:
        if _cv_os.path.exists(stop):
            _cv_say("fermato")
            _cv_sys.stdout.flush()
            _cv_os._exit(0)
        yield x


def _cv_tqdm(iterable=None, desc=None, total=None, *a, **k):
    if not _CV_MAIN or iterable is None:
        return iterable
    if desc != "Training":
        return _cv_stoppable(iterable)

    def steps():
        started = _cv_time.time()
        said = 0.0
        stop = getattr(iterable, "stop", total or 0)
        first = getattr(iterable, "start", 0)
        for x in iterable:
            yield x
            now = _cv_time.time()
            if now - said > 2.0 or x + 1 == stop:
                said = now
                _cv_say("bpasso", passo=x + 1, passi=stop, da=first, secondi=now - started)

    return steps()


_cv_tqdm_auto.tqdm = _cv_tqdm
# --- fine della parte di Cambiavoce; segue l'addestratore originale -------------------

