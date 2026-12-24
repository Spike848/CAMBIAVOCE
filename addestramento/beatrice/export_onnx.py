"""
Export Beatrice v2 (beatrice-trainer 2.0.0-rc.0) models to streaming ONNX graphs.

Graphs produced (all fp32, opset 17, dynamic block length n = number of 10 ms frames):

  phone_extractor.onnx   speaker independent (pretrained asset, identical for every model)
  pitch_estimator.onnx   speaker independent (pretrained asset, identical for every model)
  converter.onnx         model specific (speaker embeddings, VQ codebooks, vocoder nets)

Every graph is causal/streaming with explicit state tensors (in -> out).  Running the
three graphs block by block reproduces the trainer's offline ConverterNetwork.forward()
applied to [40 zeros] + input (see SPEC.md), apart from a start-up transient.

Usage:
  python export_onnx.py --checkpoint out/checkpoint_prova_00001000.pt.gz --out-dir onnx
        [--trainer-dir trainer] [--kv-cap 400] [--phone-extractor PATH] [--pitch-estimator PATH]
"""
import argparse
import gzip
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------------------
# trainer loading
# ----------------------------------------------------------------------------------------
def load_trainer_module(trainer_dir: Path):
    path = Path(trainer_dir) / "beatrice_trainer" / "__main__.py"
    spec = importlib.util.spec_from_file_location("beatrice_trainer_main", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["beatrice_trainer_main"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_models(T, checkpoint: Path, phone_extractor_file=None, pitch_estimator_file=None):
    """Returns (phone_extractor, pitch_estimator, net_g, h) in eval mode with the VQ hook
    enabled exactly as the trainer does for evaluation."""
    with gzip.open(checkpoint, "rb") as f:
        ck = torch.load(f, map_location="cpu", weights_only=True)
    h = ck.get("h") or dict(T.dict_default_hparams)
    # checkpoints written by the trainer contain the frozen extractors; the pretrained
    # fine-tuning base (assets/pretrained/151_*.pt.gz) does not -> fall back to the asset files
    if phone_extractor_file is None and "phone_extractor" not in ck:
        phone_extractor_file = T.repo_root() / h["phone_extractor_file"]
    if pitch_estimator_file is None and "pitch_estimator" not in ck:
        pitch_estimator_file = T.repo_root() / h["pitch_estimator_file"]
    pe = T.PhoneExtractor().eval().requires_grad_(False)
    if phone_extractor_file is not None:
        # The asset file, loaded as loosely as the trainer loads it.
        sd = torch.load(phone_extractor_file, map_location="cpu", weights_only=True)["phone_extractor"]
        pe.load_state_dict(sd, strict=False)
    else:
        # The trainer's own save of the same module: every weight is there.
        res = pe.load_state_dict(ck["phone_extractor"], strict=False)
        if res.missing_keys:
            raise SystemExit("Nel salvataggio mancano pesi del phone extractor (%s): la voce esportata sarebbe sbagliata." % ", ".join(res.missing_keys[:5]))
    pit = T.PitchEstimator().eval().requires_grad_(False)
    if pitch_estimator_file is not None:
        sd = torch.load(pitch_estimator_file, map_location="cpu", weights_only=True)["pitch_estimator"]
    else:
        sd = ck["pitch_estimator"]
    pit.load_state_dict(sd)
    n_speakers = ck["net_g"]["embed_speaker.weight"].shape[0]
    net_g = T.ConverterNetwork(
        pe, pit, n_speakers, h["pitch_bins"], h["hidden_channels"], h["vq_topk"],
        h["training_time_vq"], h["phone_noise_ratio"], h["floor_noise_level"],
    )
    res = net_g.load_state_dict(ck["net_g"], strict=False)
    if res.missing_keys or res.unexpected_keys:
        print("load_state_dict(net_g):", res)
    if res.missing_keys:
        # Weights left at random would give a garbled voice, not an error.
        raise SystemExit("Nel salvataggio mancano pesi della voce (%s): la voce esportata sarebbe sbagliata." % ", ".join(res.missing_keys[:5]))
    net_g.enable_hook()
    net_g.eval().requires_grad_(False)
    return pe, pit, net_g, h, ck.get("iteration")


# ----------------------------------------------------------------------------------------
# streaming building blocks (they read the trainer modules' parameters, no weight merging)
# ----------------------------------------------------------------------------------------
def conv_weight(conv):
    if hasattr(conv, "standardized_weight"):  # WSConv1d
        return conv.standardized_weight()
    return conv.weight


def stream_conv(conv, x_new, hist, weight=None):
    """Causal conv with explicit history. hist: [1, C_in, k-1]. Returns y (n frames), new hist.
    For a CausalConv1d with delay d the outputs lag the offline outputs by d frames."""
    w = conv_weight(conv) if weight is None else weight
    xin = torch.cat([hist, x_new], 2)
    y = F.conv1d(xin, w, conv.bias, groups=conv.groups)
    k = w.shape[2]
    return y, xin[:, :, xin.shape[2] - (k - 1):]


def ln_c(norm, x):
    """LayerNorm over channels of [1, C, n]."""
    if isinstance(norm, nn.Identity):
        return x
    return norm(x.transpose(1, 2)).transpose(1, 2)


class StreamStack(nn.Module):
    """Streaming version of the trainer's ConvNeXtStack.

    state layout (one tensor [1, C, S]): [embed history (ke-1) | block0 dwconv hist (k-1) | ...]
    """

    def __init__(self, stack, delay):
        super().__init__()
        self.s = stack
        self.delay = delay
        self.ke = stack.embed.weight.shape[2]
        self.k = stack.convnext[0].dwconv.weight.shape[2]
        self.nb = len(stack.convnext)
        self.state_len = (self.ke - 1) + self.nb * (self.k - 1)

    def forward(self, x, state, mask, self_attn=None, kv=None):
        """x: [1, C, n] new input frames; mask: [1, 1, n] (1 = output frame index >= 0).
        self_attn: callable(block_index, block, x) -> attention output (phone extractor)
        kv: (K, V) list per block for cross attention (prenet)."""
        s = self.s
        o = 0
        y, h_e = stream_conv(s.embed, x, state[:, :, o:o + self.ke - 1])
        o += self.ke - 1
        y = ln_c(s.norm, y) * mask
        new_states = [h_e]
        for bi, blk in enumerate(s.convnext):
            if blk.use_mha:
                identity = y
                if blk.cross_attention:
                    a = cross_attention(blk, y, kv[bi])
                else:
                    a = self_attn(bi, blk, y)
                y = a + identity
            identity = y
            z = y
            if blk.enable_scaling:
                z = z * blk.pre_scale
            z, h_b = stream_conv(blk.dwconv, z, state[:, :, o:o + self.k - 1])
            o += self.k - 1
            new_states.append(h_b)
            z = z.transpose(1, 2)
            z = blk.norm(z)
            z = blk.pwconv1(z)
            z = F.gelu(z, approximate="tanh")
            z = blk.pwconv2(z)
            if not blk.use_weight_standardization:
                z = z * blk.gamma
            if blk.enable_scaling:
                z = z * (blk.post_scale * blk.post_scale_weight)
            y = (z.transpose(1, 2) + identity) * mask
        y = ln_c(s.final_layer_norm, y) * mask
        return y, torch.cat(new_states, 2)


def cross_attention(blk, x, kv):
    """x: [1, C, n]; kv = (K [384, qk], V [384, vo]) precomputed from the speaker embedding."""
    mha = blk.mha
    k, v = kv
    q = blk.attn_norm(x.transpose(1, 2))[0]  # [n, C]
    q = mha.q_projection(q)  # [n, qk]
    n = q.shape[0]
    H = mha.num_heads
    q = q.view(n, H, mha.head_qk_channels).transpose(0, 1)  # [H, n, d]
    kk = k.view(-1, H, mha.head_qk_channels).transpose(0, 1)  # [H, L, d]
    vv = v.view(-1, H, mha.head_vo_channels).transpose(0, 1)
    att = torch.softmax(torch.matmul(q, kk.transpose(1, 2)) * (1.0 / math.sqrt(mha.head_qk_channels)), -1)
    o = torch.matmul(att, vv).transpose(0, 1).reshape(n, mha.vo_channels)
    o = mha.out_projection(o)
    return o.transpose(0, 1)[None]


# ----------------------------------------------------------------------------------------
# Phone extractor
# ----------------------------------------------------------------------------------------
class PhoneExtractorStream(nn.Module):
    """inputs : wav [1, 160 n] (16 kHz), wav_hist [1, 80], conv_state [1, 128, 328],
                kv_cache [20, cap, 256], frame_offset int64 [1]
       outputs: phone [1, 128, n] (raw head output, before VQ / rms-norm), states..."""

    def __init__(self, pe, cap):
        super().__init__()
        self.pe = pe
        self.cap = cap
        self.stack = StreamStack(pe.backbone, 0)
        fe = pe.feature_extractor
        self.convs = [fe.conv0, fe.conv1, fe.conv2, fe.conv3, fe.conv4, fe.conv5]

    def forward(self, wav, wav_hist, conv_state, kv_cache, frame_offset):
        pe = self.pe
        x = torch.cat([wav_hist, wav], 1)  # [1, 80 + 160 n]
        new_wav_hist = x[:, x.shape[1] - 80:]
        h = x[:, None, :]
        for c in self.convs:
            h = F.gelu(F.conv1d(h, c.weight, None, c.stride), approximate="tanh")
        n = h.shape[2]
        h = pe.feature_projection(h)
        cap = self.cap
        L = kv_cache.shape[1]  # == cap
        # attention masks (same for every block)
        qpos = torch.arange(n, dtype=torch.int64) + L  # positions of the new frames in [cache|new]
        kpos = torch.arange(n + L, dtype=torch.int64)
        d = qpos[:, None] - kpos[None, :]
        kidx = frame_offset - L + kpos  # absolute frame index of every key slot
        allowed = (d >= 0) & (torch.remainder(d, 4) == 0) & (kidx >= 0)[None, :]
        new_caches = []

        def self_attn(bi, blk, y):
            mha = blk.mha
            xn = blk.attn_norm(y.transpose(1, 2))[0]  # [n, C]
            qkv = F.linear(xn, mha.in_proj_weight, mha.in_proj_bias)
            C = xn.shape[1]
            q, kv_new = qkv[:, :C], qkv[:, C:]
            kv_all = torch.cat([kv_cache[bi], kv_new], 0)  # [L + n, 2C]
            new_caches.append(kv_all[kv_all.shape[0] - L:][None])
            k, v = kv_all[:, :C], kv_all[:, C:]
            H = mha.num_heads
            dh = C // H
            qh = q.reshape(n, H, dh).transpose(0, 1)
            kh = k.reshape(-1, H, dh).transpose(0, 1)
            vh = v.reshape(-1, H, dh).transpose(0, 1)
            sc = torch.matmul(qh, kh.transpose(1, 2)) * (1.0 / math.sqrt(dh))
            sc = torch.where(allowed[None], sc, torch.tensor(float("-inf")))
            att = torch.softmax(sc, -1)
            o = torch.matmul(att, vh).transpose(0, 1).reshape(n, C)
            o = mha.out_proj(o)
            return o.transpose(0, 1)[None]

        mask = torch.ones(1, 1, n)
        h, new_conv_state = self.stack(h, conv_state, mask, self_attn=self_attn)
        phone = pe.head(F.gelu(h, approximate="tanh"))
        return phone, new_wav_hist, new_conv_state, torch.cat(new_caches, 0)


# ----------------------------------------------------------------------------------------
# Pitch estimator
# ----------------------------------------------------------------------------------------
def dft_mats(win, nbins):
    j = torch.arange(win, dtype=torch.float64)[:, None]
    k = torch.arange(nbins, dtype=torch.float64)[None, :]
    ang = 2.0 * math.pi * j * k / win
    return torch.cos(ang).float(), (-torch.sin(ang)).float()


class PitchEstimatorStream(nn.Module):
    """inputs : wav [1, 160 n], wav_hist [1, 560], conv_state [1, 192, 290], frame_offset int64 [1]
       outputs: quantized_pitch int64 [1, n] (frames frame_offset-2 .. +n-3),
                pitch_features [1, 3, n] (same frames), energy [1, 1, n] (frames frame_offset-1 ..),
                new states"""

    WIN, HOP, MAXP, CWIN, NB = 560, 160, 256, 304, 64

    def __init__(self, pit):
        super().__init__()
        self.pit = pit
        self.stack = StreamStack(pit.backbone, 1)
        c, s = dft_mats(self.WIN, self.NB)
        self.register_buffer("dft_c", c)
        self.register_buffer("dft_s", s)
        kk = torch.arange(self.MAXP)[:, None]
        ll = torch.arange(self.CWIN)[None, :]
        self.register_buffer("seg_idx", (self.MAXP - 1 - kk + ll).long())  # [256, 304]
        self.register_buffer("cos_win", torch.signal.windows.cosine(self.WIN))

    def features(self, frames):
        # frames: [m, 560] -> instfreq [m, 192], corr_diff [m, 256], energy [m]
        re = frames @ self.dft_c
        im = frames @ self.dft_s
        mag = torch.sqrt(re * re + im * im)
        log_power = torch.log10(mag + 1e-5)
        # delta phase between consecutive frames (frame 0 of the batch is only a predecessor)
        dre = re[1:] * re[:-1] + im[1:] * im[:-1]
        dim_ = im[1:] * re[:-1] - re[1:] * im[:-1]
        dabs = torch.sqrt(dre * dre + dim_ * dim_) + 1e-5
        dre = dre / dabs
        dim_ = dim_ / dabs
        f = frames[1:]
        tail = f[:, self.MAXP:]  # [n, 304]
        segs = f[:, self.seg_idx]  # [n, 256, 304]; segs[k] = f[255-k : 559-k]
        corr = (segs * tail[:, None, :]).sum(-1)  # [n, 256]
        # energy terms with the same cumsum arithmetic as the trainer
        flipped_sq = f.flip(1) ** 2
        cs = torch.cumsum(flipped_sq, 1)
        e0 = cs[:, self.CWIN - 1:self.CWIN]
        ek = cs[:, self.CWIN:] - cs[:, :-self.CWIN]
        cd = torch.clamp(e0 + ek - 2.0 * corr, min=0.0) * (2.0 / self.CWIN)
        cd = torch.sqrt(cd)
        energy = torch.log10(torch.clamp(((f * self.cos_win) ** 2).sum(1), min=1e-3)) * 0.5
        return log_power[1:], dre, dim_, cd, energy

    def forward(self, wav, wav_hist, conv_state, frame_offset):
        pit = self.pit
        x = torch.cat([wav_hist, wav], 1)  # [1, 560 + 160 n]
        n = wav.shape[1] // self.HOP
        new_hist = x[:, x.shape[1] - self.WIN:]
        # n + 1 frames of 560 with hop 160: reshape trick
        xp = F.pad(x, (0, 80))  # length 160 (n + 4)
        b = xp.reshape(-1, self.HOP)  # [n + 4, 160]
        m = n + 1
        frames = torch.cat([b[0:m], b[1:m + 1], b[2:m + 2], b[3:m + 3, :80]], 1)  # [n+1, 560]
        log_power, dre, dim_, cd, energy = self.features(frames)
        fidx = frame_offset + torch.arange(n, dtype=torch.int64) - 1  # feature frame index
        dmask = (fidx >= 1).float()[:, None]
        inst = torch.cat([log_power, dre * dmask, dim_ * dmask], 1).t()[None]  # [1, 192, n]
        corr = cd.t()[None]  # [1, 256, n]
        a = F.gelu(pit.instfreq_embed_0(inst), approximate="tanh")
        a = pit.instfreq_embed_1(a)
        c = F.gelu(pit.corr_embed_0(corr), approximate="tanh")
        c = pit.corr_embed_1(c)
        feat = F.gelu(a + c, approximate="tanh") * (fidx >= 0).float()[None, None, :]
        oidx = fidx - 1  # output (logit) frame index (embed delay 1)
        omask = (oidx >= 0).float()[None, None, :]
        y, new_state = self.stack(feat, conv_state, omask)
        logits = pit.head(y)  # [1, 448, n]
        qp, pf = sample_pitch(logits, pit.pitch_bins_per_octave)
        return qp, pf, energy[None, None, :], new_hist, new_state


def sample_pitch(logits, bins_per_octave, band_width=4):
    # exact re-implementation of PitchEstimator.sample_pitch(return_features=True) for batch 1
    p = torch.softmax(logits[0], 0).t()  # [n, 448]
    nb = p.shape[1]
    unvoiced = p[:, 0:1]
    p = torch.cat([torch.full_like(unvoiced, -100.0), p[:, 1:]], 1)
    band = p[:, 0:nb - 3] + p[:, 1:nb - 2] + p[:, 2:nb - 1] + p[:, 3:nb]  # [n, 445]
    qb = torch.argmax(band, 1, keepdim=True)  # [n, 1]
    band_p = torch.gather(band, 1, qb)
    half_i = torch.clamp(qb - bins_per_octave, min=1)
    half = torch.gather(band, 1, half_i) * (qb > bins_per_octave).float()
    half = half / (band_p + 1e-6)
    dbl_i = torch.clamp(qb + bins_per_octave, max=nb - band_width)
    dbl = torch.gather(band, 1, dbl_i) * (qb <= nb - band_width - bins_per_octave).float()
    dbl = dbl / (band_p + 1e-6)
    ar = torch.arange(nb, dtype=torch.int64)[None, :]
    mask = ((qb <= ar) & (ar < qb + band_width)).float()
    qp = torch.argmax(p * mask, 1)  # [n]
    feats = torch.cat([unvoiced, half, dbl], 1).t()[None]  # [1, 3, n]
    return qp[None], feats


# ----------------------------------------------------------------------------------------
# Converter (waveform generator nets)
# ----------------------------------------------------------------------------------------
class ConverterStream(nn.Module):
    """inputs : phone [1,128,n] (raw, from phone_extractor.onnx), quantized_pitch int64 [1,n],
                pitch_features [1,3,n], energy [1,1,n] (from pitch_estimator.onnx),
                speaker_id int64 [1], pitch_shift_semitones f32 [1], formant_shift_semitones f32 [1],
                vq_strength f32 [1], conv_state [1,256,268], frame_offset int64 [1]
       outputs: ir_amp [1,n,257], ir_phase [1,n,257], aperiodicity [1,n,240], post_filter [1,n,512],
                pitch_hz [1,n] (all for frames frame_offset-2 .. frame_offset+n-3), conv_state_out"""

    def __init__(self, net_g):
        super().__init__()
        g = net_g
        self.g = g
        voc = g.vocoder
        self.prenet = StreamStack(voc.prenet, 2)
        self.irg = StreamStack(voc.ir_generator, 0)
        self.apg = StreamStack(voc.aperiodicity_generator, 0)
        self.pfg = StreamStack(voc.post_filter_generator, 0)
        self.state_len = self.prenet.state_len + self.irg.state_len + self.apg.state_len + self.pfg.state_len
        # precompute cross-attention K/V of every speaker: [n_spk, n_blocks, 2, 384, 128]
        n_spk = g.embed_speaker.weight.shape[0]
        emb = g.key_value_speaker_embedding.weight.view(
            n_spk, g.key_value_speaker_embedding_length, g.key_value_speaker_embedding_channels)
        kvs = []
        with torch.no_grad():
            for blk in voc.prenet.convnext:
                kv = blk.mha.kv_projection(emb)  # [n_spk, 384, qk+vo]
                k, v = kv.split([blk.mha.qk_channels, blk.mha.vo_channels], 2)
                kvs.append(torch.stack([k, v], 1))
        self.register_buffer("spk_kv", torch.stack(kvs, 1).contiguous())
        self.register_buffer("codebooks", g.vq.codebooks.float().clone())
        self.topk = g.vq.topk
        self.bins_per_octave = g.frozen_modules["pitch_estimator"].pitch_bins_per_octave

    def forward(self, phone, quantized_pitch, pitch_features, energy, speaker_id,
                pitch_shift_semitones, formant_shift_semitones, vq_strength, conv_state, frame_offset):
        g = self.g
        n = phone.shape[2]
        # --- VQ (kNN-like, top-k mean of the target speaker's codebook) ---
        codes = torch.index_select(self.codebooks, 0, speaker_id)[0]  # [512, 128]
        q = F.normalize(phone, dim=1, eps=1e-6)[0].t()  # [n, 128]
        sim = q @ codes.t()  # [n, 512]
        _, idx = torch.topk(sim, self.topk, 1)
        vq = codes[idx].mean(1).t()[None]  # [1, 128, n]
        ph = phone + (vq - phone) * vq_strength
        ph = ph * torch.rsqrt(ph.pow(2).mean(1, keepdim=True) + torch.finfo(torch.float).eps)
        # --- pitch shift ---
        qp = quantized_pitch
        shift = torch.round(pitch_shift_semitones * (self.bins_per_octave / 12.0)).long()
        qp = torch.where(qp == 0, qp, torch.clamp(qp + shift, 1, g.pitch_bins - 1))
        pitch_hz = 55.0 * torch.pow(2.0, qp.float() / self.bins_per_octave)
        # --- frame embedding ---
        pf = torch.cat([energy, pitch_features], 1)
        fsi = torch.clamp(torch.round((formant_shift_semitones + 2.0) * 2.0).long(), 0, 8)
        cond = g.embed_speaker(speaker_id) + g.embed_formant_shift(fsi)  # [1, 256]
        x = g.embed_phone(ph) + g.embed_quantized_pitch(qp).transpose(1, 2) + g.embed_pitch_features(pf) + cond[:, :, None]
        x = F.silu(x)
        # --- vocoder nets ---
        kv_all = torch.index_select(self.spk_kv, 0, speaker_id)[0]  # [nb, 2, 384, 128]
        kv = [(kv_all[i, 0], kv_all[i, 1]) for i in range(kv_all.shape[0])]
        oidx = frame_offset + torch.arange(n, dtype=torch.int64) - 2
        mask = (oidx >= 0).float()[None, None, :]
        o = 0
        s1 = conv_state[:, :, o:o + self.prenet.state_len]; o += self.prenet.state_len
        s2 = conv_state[:, :, o:o + self.irg.state_len]; o += self.irg.state_len
        s3 = conv_state[:, :, o:o + self.apg.state_len]; o += self.apg.state_len
        s4 = conv_state[:, :, o:o + self.pfg.state_len]
        x, n1 = self.prenet(x, s1, mask, kv=kv)
        voc = g.vocoder
        ir, n2 = self.irg(x, s2, mask)
        ir = F.silu(ir)
        ir = F.conv1d(ir, conv_weight(voc.ir_generator_post), voc.ir_generator_post.bias) * voc.ir_scale
        half = ir.shape[1] // 2 + 1  # 257
        ir_amp = torch.exp(ir[:, :half])
        ph_raw = ir[:, half:]  # 255 channels
        z = torch.zeros_like(ph_raw[:, :1])
        ir_phase = torch.cat([z, ph_raw, z], 1)
        alt = torch.zeros(half)
        alt[1::2] = math.pi
        ir_phase = ir_phase + alt[None, :, None]
        ap, n3 = self.apg(x, s3, mask)
        ap = F.silu(ap)
        ap = F.conv1d(ap, conv_weight(voc.aperiodicity_generator_post)) * voc.aperiodicity_scale
        pf_, n4 = self.pfg(x, s4, mask)
        pf_ = F.silu(pf_)
        pf_ = F.conv1d(pf_, conv_weight(voc.post_filter_generator_post)) * voc.post_filter_scale
        one = torch.zeros(pf_.shape[1])
        one[0] = 1.0
        pf_ = pf_ + one[None, :, None]
        return (ir_amp.transpose(1, 2), ir_phase.transpose(1, 2), ap.transpose(1, 2),
                pf_.transpose(1, 2), pitch_hz, torch.cat([n1, n2, n3, n4], 2))


# ----------------------------------------------------------------------------------------
def export_all(T, checkpoint, out_dir: Path, kv_cap=400, phone_extractor_file=None,
               pitch_estimator_file=None, which=("phone", "pitch", "converter"), n_example=8,
               suffix=""):
    out_dir.mkdir(parents=True, exist_ok=True)
    pe, pit, net_g, h, iteration = load_models(T, checkpoint, phone_extractor_file, pitch_estimator_file)
    pe.remove_weight_norm()  # plain conv weights (numerically equivalent)
    net_g.vq.disable_hook()  # the phone graph must output the raw head output (VQ is in converter.onnx)
    n_spk = net_g.embed_speaker.weight.shape[0]
    n = n_example
    fo = torch.tensor([12], dtype=torch.int64)
    info = {"checkpoint": str(checkpoint), "iteration": iteration, "n_speakers": n_spk,
            "kv_cap": kv_cap, "graphs": {}}

    def do_export(model, args, name, in_names, out_names, dyn):
        path = out_dir / name
        with torch.no_grad():
            torch.onnx.export(model, args, str(path), input_names=in_names, output_names=out_names,
                              dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)
        info["graphs"][name] = {"inputs": in_names, "outputs": out_names, "bytes": path.stat().st_size}
        print("exported", path, path.stat().st_size)

    if "phone" in which:
        m = PhoneExtractorStream(pe, kv_cap).eval()
        nb = len(pe.backbone.convnext)
        args = (torch.randn(1, 160 * n) * 0.1, torch.zeros(1, 80), torch.zeros(1, 128, m.stack.state_len),
                torch.zeros(nb, kv_cap, 256), fo)
        do_export(m, args, f"phone_extractor{suffix}.onnx",
                  ["wav", "wav_hist", "conv_state", "kv_cache", "frame_offset"],
                  ["phone", "wav_hist_out", "conv_state_out", "kv_cache_out"],
                  {"wav": {1: "samples"}, "phone": {2: "frames"}})
        info["phone_conv_state_len"] = m.stack.state_len
        info["phone_kv_blocks"] = nb
    if "pitch" in which:
        m = PitchEstimatorStream(pit).eval()
        args = (torch.randn(1, 160 * n) * 0.1, torch.zeros(1, 560), torch.zeros(1, 192, m.stack.state_len), fo)
        do_export(m, args, f"pitch_estimator{suffix}.onnx",
                  ["wav", "wav_hist", "conv_state", "frame_offset"],
                  ["quantized_pitch", "pitch_features", "energy", "wav_hist_out", "conv_state_out"],
                  {"wav": {1: "samples"}, "quantized_pitch": {1: "frames"},
                   "pitch_features": {2: "frames"}, "energy": {2: "frames"}})
        info["pitch_conv_state_len"] = m.stack.state_len
    if "converter" in which:
        m = ConverterStream(net_g).eval()
        args = (torch.randn(1, 128, n), torch.randint(1, 448, (1, n)), torch.rand(1, 3, n), torch.randn(1, 1, n),
                torch.tensor([0]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([1.0]),
                torch.zeros(1, 256, m.state_len), fo)
        do_export(m, args, f"converter{suffix}.onnx",
                  ["phone", "quantized_pitch", "pitch_features", "energy", "speaker_id",
                   "pitch_shift_semitones", "formant_shift_semitones", "vq_strength", "conv_state", "frame_offset"],
                  ["ir_amp", "ir_phase", "aperiodicity", "post_filter", "pitch_hz", "conv_state_out"],
                  {"phone": {2: "frames"}, "quantized_pitch": {1: "frames"}, "pitch_features": {2: "frames"},
                   "energy": {2: "frames"}, "ir_amp": {1: "frames"}, "ir_phase": {1: "frames"},
                   "aperiodicity": {1: "frames"}, "post_filter": {1: "frames"}, "pitch_hz": {1: "frames"}})
        info["converter_conv_state_len"] = m.state_len
        # DSP constants needed by the Rust side
        torch.save({"ir_window": net_g.vocoder.ir_window.detach().clone()}, out_dir / "dsp_consts.pt")
        win = net_g.vocoder.ir_window.detach().float().numpy()
        win.astype("<f4").tofile(out_dir / "ir_window.f32")
        info["ir_window_file"] = "ir_window.f32 (512 little-endian f32)"
        # speaker metadata from paraphernalia toml (if present next to the checkpoint)
        info["speakers"] = speaker_metadata(Path(checkpoint), n_spk)
    with open(out_dir / f"model_info{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return info


def speaker_metadata(checkpoint: Path, n_spk):
    import tomllib
    name = checkpoint.name
    tomlf = None
    if name.startswith("checkpoint_") and name.endswith(".pt.gz"):
        stem = name[len("checkpoint_"):-len(".pt.gz")]
        tomlf = checkpoint.parent / f"paraphernalia_{stem}" / f"beatrice_paraphernalia_{stem}.toml"
    if tomlf is None or not tomlf.is_file():
        # checkpoint_latest has no paraphernalia of its own: the newest one
        # in the same folder describes the same speakers.
        found = sorted(checkpoint.parent.glob("paraphernalia_*/*.toml"), key=lambda p: p.stat().st_mtime)
        tomlf = found[-1] if found else None
    if tomlf is not None:
        if tomlf.is_file():
            with open(tomlf, "rb") as f:
                d = tomllib.load(f)
            return [{"id": int(k), "name": v.get("name"), "average_pitch_midi": v.get("average_pitch")}
                    for k, v in sorted(d.get("voice", {}).items(), key=lambda kv: int(kv[0]))]
    return [{"id": i, "name": None, "average_pitch_midi": None} for i in range(n_spk)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=HERE / "onnx")
    ap.add_argument("--trainer-dir", type=Path, default=HERE / "trainer")
    ap.add_argument("--kv-cap", type=int, default=400,
                    help="phone-extractor self-attention history in 10 ms frames (multiple of 4)")
    ap.add_argument("--phone-extractor", type=Path, default=None)
    ap.add_argument("--pitch-estimator", type=Path, default=None)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--only", default="phone,pitch,converter")
    a = ap.parse_args()
    assert a.kv_cap % 4 == 0
    T = load_trainer_module(a.trainer_dir)
    export_all(T, a.checkpoint, a.out_dir, a.kv_cap, a.phone_extractor, a.pitch_estimator,
               tuple(a.only.split(",")), suffix=a.suffix)


if __name__ == "__main__":
    main()
