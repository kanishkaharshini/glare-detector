"""Report page. Usage: streamlit run app.py"""
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from run import process

HERE = Path(__file__).parent
CLIPS, OUT = HERE / "data/clips", HERE / "outputs"
NAMES = {"high": "High beam", "low": "Low beam", "not sure": "Not sure"}

st.set_page_config(page_title="High-beam glare detector", layout="wide")
st.title("High-beam glare detector")

upload = st.file_uploader("Night road video", type=["mp4", "mov", "webm"])
clips = {p.stem: p for p in sorted(CLIPS.glob("*.mp4"))}
choice = st.selectbox("Or a sample clip", list(clips), index=None, placeholder="Choose")

path = None
if upload:
    data = upload.getvalue()
    path = OUT / "uploads" / f"{hashlib.md5(data).hexdigest()[:10]}{Path(upload.name).suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
elif choice:
    path = clips[choice]

if path is None:
    st.stop()

if st.session_state.get("path") != str(path):
    bar = st.progress(0.0, "Reading the video")
    st.session_state.rows, st.session_state.video = process(path, OUT, lambda done: bar.progress(done, "Reading the video"))
    st.session_state.path = str(path)
    bar.empty()

rows = pd.DataFrame(st.session_state.rows)
if rows.empty:
    st.info("No oncoming vehicles found.")
    st.stop()

rows["beam"] = rows["beam"].map(NAMES)
count = rows["beam"].value_counts()
for column, (label, value) in zip(st.columns(4), [
        ("Vehicles", len(rows)), *((name, int(count.get(name, 0))) for name in NAMES.values())]):
    column.metric(label, value)

left, right = st.columns([3, 2])
left.video(st.session_state.video)
view = rows.rename(columns={"vehicle": "Vehicle", "first_second": "From (s)", "last_second": "To (s)",
                            "chance_high": "Chance of high beam", "beam": "Beam"})
right.dataframe(view, hide_index=True, height=420, column_config={
    "Chance of high beam": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent")})
right.download_button("Download table", view.to_csv(index=False), f"{path.stem}.csv", "text/csv")

st.caption("This is an estimate from video, not a legal measurement of brightness. Do not use it to fine anyone.")
