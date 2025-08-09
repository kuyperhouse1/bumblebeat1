
import streamlit as st
import numpy as np
import math, base64, io, wave, contextlib

st.set_page_config(page_title="Bumblebeat — Heart-Sound Stability (Demo)", page_icon="💛", layout="centered")
st.title("Bumblebeat — Heart-Sound Stability (Demo)")
st.caption("Wellness feedback only — not diagnosis.")

# ---------- WAV decoding ----------
def parse_wav_bytes(data: bytes):
    bio = io.BytesIO(data)
    with contextlib.closing(wave.open(bio, 'rb')) as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)

    if sw == 1:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128
        full = 127.0
    elif sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.int32)
        full = 32767.0
    elif sw == 3:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        b = (a[:,0].astype(np.int32) | (a[:,1].astype(np.int32) << 8) | (a[:,2].astype(np.int32) << 16))
        sign = (b & 0x800000) != 0
        b = b - (1 << 24) * sign
        arr = b
        full = (1 << 23) - 1
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.int64)
        full = (1 << 31) - 1
    else:
        st.error(f"Unsupported WAV sample width: {sw} bytes")
        return None, None

    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)

    x = (arr / full).astype(np.float32)
    return x, int(sr)

# ---------- Feature embedding (band energy stats, 20..600 Hz) ----------
def embed_bands(x: np.ndarray, sr: int, nfft: int = 1024, hop: int = 512, bands: int = 16,
                fmin: float = 20.0, fmax: float = 600.0) -> np.ndarray:
    if len(x) < nfft:
        x = np.pad(x, (0, nfft - len(x)))

    w = np.hanning(nfft).astype(np.float32)
    frames = max(1, (len(x) - nfft)//hop + 1)

    freqs = np.fft.rfftfreq(nfft, d=1.0/sr)
    edges = np.geomspace(fmin, fmax, bands + 1)
    masks = [(freqs >= edges[i]) & (freqs < edges[i+1]) for i in range(bands)]

    E = np.zeros((frames, bands), dtype=np.float32)
    for i in range(frames):
        seg = x[i*hop:i*hop+nfft] * w
        P = (np.abs(np.fft.rfft(seg))**2).astype(np.float32)
        for b, m in enumerate(masks):
            E[i, b] = np.log1p(float(np.sum(P[m])))

    mu = E.mean(axis=0)
    sd = E.std(axis=0)
    feat = np.concatenate([mu, sd]).astype(np.float32)

    nrm = float(np.linalg.norm(feat) + 1e-9)
    feat /= nrm
    return feat

def pack_baseline(vec: np.ndarray) -> str:
    return base64.b64encode(vec.astype(np.float32).tobytes()).decode("ascii")

def unpack_baseline(tok: str) -> np.ndarray:
    buf = base64.b64decode(tok.encode("ascii"))
    return np.frombuffer(buf, dtype=np.float32)

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-12))

def status_from_score(score: float) -> str:
    if score >= 88: return "Similar"
    if score >= 83: return "A little different (pending)"
    return "Different (needs confirm)"  # user should re-record up to 3 times

# ---------- UI ----------
st.subheader("1) Create your baseline")
st.write("Upload exactly **3 WAV files** (20–30 s each) from the same chest spot (e.g., Stemoscope).")

bfiles = st.file_uploader("Baseline WAVs (3 files)", type=["wav"], accept_multiple_files=True, key="baseline")

colA, colB = st.columns(2)
with colA:
    build = st.button("Build baseline", type="primary")
with colB:
    clear = st.button("Clear baseline")

if "baseline_token" not in st.session_state:
    st.session_state["baseline_token"] = None

if clear:
    st.session_state["baseline_token"] = None
    st.success("Baseline cleared.")

if build:
    if not bfiles or len(bfiles) != 3:
        st.error("Please upload exactly 3 WAV files.")
    else:
        feats = []
        for f in bfiles:
            data = f.read()
            x, sr = parse_wav_bytes(data)
            if x is None: st.stop()
            feats.append(embed_bands(x, sr))
        B = np.mean(np.stack(feats, axis=0), axis=0)
        B = B / (np.linalg.norm(B) + 1e-9)
        tok = pack_baseline(B)
        st.session_state["baseline_token"] = tok
        st.success("Baseline ready.")

if st.session_state["baseline_token"]:
    st.info("You can **download** your baseline token to reuse later, or paste an existing token below.")
    st.download_button("Download baseline token", data=st.session_state["baseline_token"], file_name="baseline_token.txt")
    tok_in = st.text_area("Paste an existing baseline token (optional)", value="", height=80, placeholder="Paste token here…")
    if tok_in.strip():
        st.session_state["baseline_token"] = tok_in.strip()
        st.success("Baseline token replaced from pasted value.")

st.divider()
st.subheader("2) Weekly check-in")
st.write("Upload **one** WAV to compare to your baseline.")

cfile = st.file_uploader("Check-in WAV", type=["wav"], key="checkin")
analyze = st.button("Analyze")

if analyze:
    tok = st.session_state.get("baseline_token")
    if not tok:
        st.error("No baseline yet. Please build or paste a baseline token above.")
    elif not cfile:
        st.error("Please upload a check-in WAV.")
    else:
        data = cfile.read()
        x, sr = parse_wav_bytes(data)
        if x is None: st.stop()
        f = embed_bands(x, sr)
        B = unpack_baseline(tok)
        sim = cosine(B, f)
        score = round(100.0 * sim, 1)
        st.metric("Similarity score", f"{score}")
        st.caption("Neutral language: no diagnosis.")
        st.success(f"Status: **{status_from_score(score)}**")
        st.write(
            "If it's not **Similar**, re-record up to **three** times in a quiet room, same spot, to confirm."
        )

st.divider()
st.caption("© Bumblebeat — wellness feedback, not diagnosis.")
