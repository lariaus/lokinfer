"""Phase 3 F1: the speech front end (src/speech) against its references (docs/impl-notes/phase3-plan.md).

- resampler: torchaudio.functional.resample(sinc_interp_kaiser, kaiser_best) run in float64 (torchaudio's own float32
  path builds its kernel in f32 and is off by up to ~1e-5 at 11.025 / 22.05 / 44.1 kHz; ours is built in double);
- log-mel: an f64 numpy port of the HF recipe (tight) and transformers' Qwen3ASRFeatureExtractor itself (f32, looser);
- N_a, the quiet-point split (= reference.split_long), the WAV reader on files written here and by macOS tools.
"""
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lokinfer import _lokinfer as C  # noqa: E402

S = C.speech
KW = dict(resampling_method="sinc_interp_kaiser", lowpass_filter_width=64, rolloff=0.9475937167399596,
          beta=14.769656459379492)


def _torch_resample64(x, sr):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("torchaudio.functional")
    return tf.resample(torch.from_numpy(x.astype(np.float64)), sr, 16000, **KW).numpy()


@pytest.mark.parametrize("sr", [8000, 11025, 22050, 24000, 32000, 44100, 48000, 96000])
@pytest.mark.parametrize("n", [1, 7, 1003, None])  # None: 1.5 s
def test_resample_matches_torchaudio(sr, n):
    rng = np.random.default_rng(sr)
    x = (rng.standard_normal(n or int(1.5 * sr)) * 0.3).astype(np.float32)
    ref = _torch_resample64(x, sr)
    y = S.resample(x, sr, 16000)
    assert y.shape == ref.shape
    # f32 sums (NEON dot / GEMM over the dense kernel): error scales with the signal. Measured 2026-12-09 at 1.5 s,
    # max |diff| / peak: ours <= 5.8e-7, torchaudio's own f32 path 4.4e-7 .. 2.3e-5 (11.025 kHz) vs the same f64 reference
    assert np.abs(y - ref).max() <= 1e-6 * max(1.0, float(np.abs(x).max())), np.abs(y - ref).max()


def test_resample_long_input_threads_match():
    # > 1 s of output runs in parallel blocks: same result as one block at a time (block edges are exact)
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(44100 * 5 + 17) * 0.3).astype(np.float32)
    ref = _torch_resample64(x, 44100)
    assert np.abs(S.resample(x, 44100, 16000) - ref).max() <= 1e-6 * float(np.abs(x).max())


def test_16k_mono_passes_through_bit_exact():
    x = np.random.default_rng(2).standard_normal(16000).astype(np.float32)
    assert np.array_equal(S.to_model_input(x, 16000, 1), x)


def test_downmix_then_resample():
    rng = np.random.default_rng(3)
    st = (rng.standard_normal((48000, 2)) * 0.2).astype(np.float32)
    mono = st.mean(axis=1, dtype=np.float32)
    assert np.allclose(S.downmix(st.reshape(-1), 2), mono, atol=1e-7)
    y = S.to_model_input(st.reshape(-1), 48000, 2)
    assert np.abs(y - _torch_resample64(mono, 48000)).max() <= 1e-6 * max(1.0, float(np.abs(mono).max()))


def test_bad_rates_fail_cleanly():
    x = np.zeros(100, np.float32)
    with pytest.raises(RuntimeError, match="positive"):
        S.to_model_input(x, 0, 1)
    with pytest.raises(RuntimeError, match="too large"):
        S.resample(x, 16001 * 997, 16000)


# ---- log-mel -----------------------------------------------------------------------------------------------------

def _mel64(x):
    from transformers.audio_utils import mel_filter_bank
    fb = mel_filter_bank(num_frequency_bins=201, num_mel_filters=128, min_frequency=0.0, max_frequency=8000.0,
                         sampling_rate=16000, norm="slaney", mel_scale="slaney")
    x = x.astype(np.float64)
    if len(x) < 8000:
        x = np.pad(x, (0, 8000 - len(x)))
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
    xp = np.pad(x, 200, mode="reflect")
    F = len(x) // 160
    fr = np.stack([xp[i * 160:i * 160 + 400] * w for i in range(F)])
    L = np.log10(np.maximum((np.abs(np.fft.rfft(fr, axis=1)) ** 2) @ fb, 1e-10))
    return ((np.maximum(L, L.max() - 8) + 4) / 4).T  # [128, F]


def _audio(kind, secs):
    if kind == "speech":
        from models.qwen3_asr import clips
        x = clips.load("s30")
        return np.ascontiguousarray(x[: int(16000 * secs)], dtype=np.float32)
    rng = np.random.default_rng(int(secs * 100))
    x = (rng.standard_normal(int(16000 * secs)) * 0.05).astype(np.float32)
    x[: len(x) // 3] *= 1e-3  # a quiet stretch: exercises the max - 8 floor
    return x


@pytest.mark.parametrize("kind,secs", [("noise", 0.3), ("noise", 2.0), ("noise", 7.37), ("noise", 30.0),
                                       ("speech", 4.2), ("speech", 30.0)])
def test_log_mel_matches_reference(kind, secs):
    try:
        x = _audio(kind, secs)
    except Exception as e:  # noqa: BLE001 - the clip set is a local download
        pytest.skip(f"no golden audio: {e}")
    F, f = S.log_mel(x)
    assert f.shape == ((F + 99) // 100, 128, 100)
    ours = f.transpose(1, 0, 2).reshape(128, -1)
    assert not ours[:, F:].any(), "the time pad must be 0.0"
    ref = _mel64(x)
    assert ref.shape[1] == F
    # f32 like the reference: transformers' own extractor is up to 2.1e-5 from the f64 port on these inputs
    # (measured 2026-11-14), ours up to 1.9e-5
    assert np.abs(ours[:, :F] - ref).max() <= 3e-5
    from models.qwen3_asr import reference as R
    h = R.processor().feature_extractor(x, sampling_rate=16000, return_tensors="np", padding=True,
                                        return_attention_mask=True)
    assert int(h["attention_mask"][0].sum()) == F
    assert h["input_features"][0].shape == ours.shape
    assert np.abs(h["input_features"][0] - ours).max() <= 4e-5  # both f32 (measured <= 2.3e-5)
    assert S.qwen_audio_tokens(F) == R.n_audio_tokens(F)


def test_audio_token_formula():
    from models.qwen3_asr import reference as R
    for F in list(range(1, 400)) + [3000, 120000, 180001]:
        assert S.qwen_audio_tokens(F) == R.n_audio_tokens(F), F


# ---- quiet-point split --------------------------------------------------------------------------------------------

def test_split_matches_reference():
    from models.qwen3_asr import reference as R
    rng = np.random.default_rng(5)
    x = (rng.standard_normal(16000 * 25) * 0.3).astype(np.float32)
    for gap in (4.1, 9.7, 13.2, 19.9):  # quiet stretches near the 6 s boundaries
        g = int(gap * 16000)
        x[g:g + 3000] *= 1e-3
    for max_sec, search in ((6.0, 1.0), (6.0, 2.5), (30.0, 5.0), (5.0, 0.004)):
        pieces = R.split_long(x, max_sec=max_sec, search_sec=search)
        ref = np.cumsum([0] + [len(p) for p in pieces]).tolist()
        cuts = S.split_quiet(x, int(max_sec * 16000), int(search * 16000), 1600)
        assert cuts == ref, (max_sec, search, cuts, ref)


# ---- WAV ------------------------------------------------------------------------------------------------------------

def _riff(chunks):
    body = b"WAVE" + b"".join(cid + struct.pack("<I", len(data)) + data + (b"\0" if len(data) & 1 else b"")
                              for cid, data in chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _fmt(fmt, ch, sr, bits, extensible=False):
    ba = ch * bits // 8
    base = struct.pack("<HHIIHH", 0xFFFE if extensible else fmt, ch, sr, sr * ba, ba, bits)
    if not extensible:
        return base
    guid = struct.pack("<H", fmt) + bytes([0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
                                           0x9B, 0x71])
    return base + struct.pack("<HHI", 22, bits, 3) + guid


@pytest.mark.parametrize("bits,fmt,ext", [(8, 1, False), (16, 1, False), (24, 1, False), (32, 1, False),
                                          (32, 3, False), (64, 3, False), (16, 1, True), (32, 3, True)])
def test_wav_encodings(bits, fmt, ext):
    rng = np.random.default_rng(bits)
    ref = np.clip(rng.standard_normal((300, 2)) * 0.3, -1, 0.999).astype(np.float64)
    if fmt == 3:
        raw = ref.astype(np.float32 if bits == 32 else np.float64).tobytes()
        expect = ref.astype(np.float32)
    else:
        q = np.round(ref * 2 ** (bits - 1)).astype(np.int64)
        expect = (q / 2 ** (bits - 1)).astype(np.float32)
        if bits == 8:
            raw = (q + 128).astype(np.uint8).tobytes()
        elif bits == 24:
            b = q.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
            raw = b.tobytes()
        else:
            raw = q.astype({16: "<i2", 32: "<i4"}[bits]).tobytes()
    data = _riff([(b"fmt ", _fmt(fmt, 2, 22050, bits, ext)), (b"LIST", b"odd"), (b"data", raw)])
    rate, x = S.read_wav(data)
    assert rate == 22050 and x.shape == (300, 2)
    assert np.allclose(x, expect, atol=1e-7)


def test_wav_streamed_and_truncated_sizes():
    raw = np.arange(-50, 50, dtype="<i2").tobytes()
    for size in (0, 0xFFFFFFFF, 10 ** 6):  # unknown / streamed / past the end: read to the end of the file
        fmt = _fmt(1, 1, 16000, 16)
        body = (b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", size) + raw + b"\x07")
        rate, x = S.read_wav(b"RIFF" + struct.pack("<I", len(body)) + body)
        assert x.shape == (100, 1)  # the odd trailing byte (half a sample) is dropped
        assert np.allclose(x[:, 0], np.arange(-50, 50) / 32768.0)


@pytest.mark.parametrize("data,msg", [
    (b"RIFX" + b"\0" * 40, "RIFX"), (b"FORM" + b"\0" * 40, "RIFF/WAVE"),
    (_riff([(b"fmt ", _fmt(7, 1, 8000, 8)), (b"data", b"\0" * 8)]), "unsupported"),  # mu-law
    (_riff([(b"fmt ", _fmt(1, 1, 8000, 16))]), "no data"),
    (_riff([(b"data", b"\0" * 8)]), "no fmt"),
])
def test_wav_errors(data, msg):
    with pytest.raises(RuntimeError, match=msg):
        S.read_wav(data)


@pytest.mark.skipif(not shutil.which("afconvert") or not shutil.which("say"), reason="macOS tools")
def test_wav_from_macos_tools(tmp_path):
    # `say` / afconvert write a 4 KB FLLR chunk before `data`: a fixed-offset parser breaks on them
    aiff, wav = tmp_path / "t.aiff", tmp_path / "t.wav"
    subprocess.run(["say", "-o", str(aiff), "testing one two three"], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(aiff), str(wav)], check=True)
    raw = wav.read_bytes()
    assert b"FLLR" in raw[:8192]
    rate, x = S.read_wav_file(str(wav))
    with wave.open(str(wav)) as w:
        ref = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()) / 32768.0
        assert rate == w.getframerate() == 16000
    assert x.shape == ref.shape and np.allclose(x, ref, atol=1e-7)


def test_wav_s24_in_32_and_rf64():
    v = np.array([0, 1, -1, 4194304, -8388608, 8388607], np.int64)  # 24-bit values in 4-byte LSB-justified slots
    raw = (v & 0xFFFFFF).astype("<u4").tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 64000, 4, 24)
    rate, x = S.read_wav(_riff([(b"fmt ", fmt), (b"data", raw)]))
    assert np.allclose(x[:, 0], v / 8388608.0)
    # RF64: 0xFFFFFFFF sizes + a ds64 chunk; the data reads to the end of the file
    fmt16 = _fmt(1, 1, 8000, 16)
    pcm = np.arange(10, dtype="<i2").tobytes()
    body = (b"WAVE" + b"ds64" + struct.pack("<I", 28) + struct.pack("<QQQI", 0, len(pcm), 10, 0) + b"fmt " +
            struct.pack("<I", len(fmt16)) + fmt16 + b"data" + struct.pack("<I", 0xFFFFFFFF) + pcm)
    rate, x = S.read_wav(b"RF64" + struct.pack("<I", 0xFFFFFFFF) + body)
    assert rate == 8000 and np.allclose(x[:, 0], np.arange(10) / 32768.0)


def test_stereo_channels_are_not_mixed_up():
    left = np.sin(np.arange(1600) * 0.05).astype(np.float32)
    right = np.zeros(1600, np.float32)
    raw = np.stack([np.round(left * 32767), np.round(right * 32767)], axis=1).astype("<i2").tobytes()
    rate, x = S.read_wav(_riff([(b"fmt ", _fmt(1, 2, 16000, 16)), (b"data", raw)]))
    assert np.allclose(x[:, 0], left, atol=1e-4) and not x[:, 1].any()
    assert np.allclose(S.to_model_input(x.reshape(-1), 16000, 2), left / 2, atol=1e-4)


def test_crafted_rates_and_channels_fail_cleanly():
    # code review 2026-11-15: a WAV header claiming 2^31 - 1 Hz overflowed the kernel size and aborted the process
    x = np.zeros(16, np.float32)
    with pytest.raises(RuntimeError, match="too large"):
        S.resample(x, 2147483647, 16000)
    raw = np.zeros(8, "<i2").tobytes()
    rate, w = S.read_wav(_riff([(b"fmt ", _fmt(1, 1, 2147483647, 16)), (b"data", raw)]))
    with pytest.raises(RuntimeError, match="too large"):
        S.to_model_input(w.reshape(-1), rate, 1)
    with pytest.raises(RuntimeError, match="channels"):
        S.downmix(x, 0)
    with pytest.raises(RuntimeError, match="log_mel"):
        S.log_mel(x, hop=0)
