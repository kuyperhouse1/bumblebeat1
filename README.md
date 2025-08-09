
# Bumblebeat — Heart-Sound Stability (Demo)

**Wellness feedback, not diagnosis.**

This Streamlit app lets a user:
- Build a personal baseline from **3 WAV** stethoscope recordings.
- Upload a weekly check-in WAV and get a **neutral similarity score**:
  - Similar
  - A little different (pending)
  - Different (needs confirm — re-record up to 3 times)

## Run locally
```bash
pip install -r requirements.txt
streamlit run bumblebeat_streamlit_app.py
```

## Deploy on Streamlit Community Cloud
1. Push this repo to GitHub.
2. Go to https://streamlit.io → Community Cloud → **New app**.
3. Pick your repo; set main file to `bumblebeat_streamlit_app.py`.
4. **Deploy.** You’ll get a public URL.

## Notes
- WAV PCM (8/16/24/32 bit) mono/stereo supported; mono is preferred.
- Keep placement & environment consistent for best results.
- This is a non-diagnostic demo (you-vs-you only).
