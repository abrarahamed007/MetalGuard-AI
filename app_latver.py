import base64
import html
import io
import os
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="MetalGuard AI | Steel Defect Intelligence",
                   page_icon="🏭", layout="wide", initial_sidebar_state="expanded")

# Newer Streamlit uses width="stretch"; older releases use use_container_width.
WIDE = ({"width": "stretch"} if tuple(map(int, st.__version__.split(".")[:2])) >= (1, 50)
        else {"use_container_width": True})
APP_DIR = os.path.dirname(os.path.abspath(__file__))
CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
DISPLAY_NAMES = {
    "crazing": "Crazing", "inclusion": "Inclusion", "patches": "Patches",
    "pitted_surface": "Pitted Surface", "rolled-in_scale": "Rolled-in Scale", "scratches": "Scratches"
}
DESCRIPTIONS = {
    "crazing": "Fine cracks appearing on the steel surface.",
    "inclusion": "Foreign particles trapped inside the steel.",
    "patches": "Irregular patches or marks on the surface.",
    "pitted_surface": "Small holes or cavities on the steel.",
    "rolled-in_scale": "Oxide layers pressed into the steel during rolling.",
    "scratches": "Linear marks or grooves on the surface."
}
PAGES = ["Dashboard", "Defect Detection", "Analytics", "About Model"]
ICONS = dict(zip(PAGES, ["⌂", "⌕", "▥", "ⓘ"]))


def html_block(markup):
    st.markdown(markup, unsafe_allow_html=True)


html_block("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Space+Grotesk:wght@600;700&display=swap');
.stApp{background:radial-gradient(ellipse at 80% 0,rgba(35,137,245,.18),transparent 40%),#060D1B;color:#F4F8FF}
html,body,.stApp p,.stApp label,.stApp button{font-family:'DM Sans',sans-serif}
h1,h2,h3,.title,.big{font-family:'Space Grotesk',sans-serif!important;color:#fff!important}
.block-container{max-width:1450px;padding-top:3.5rem}
.stApp p,.stApp li,.stApp label{color:#D5E0EF}
[data-testid="stHeader"]{background:rgba(6,13,27,.85)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0A1730,#07101F);border-right:1px solid #1D3A66}
[data-testid="stSidebar"] [role="radiogroup"]{gap:6px}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:12px 16px;border-radius:12px}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child:not(:only-child){display:none}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#10264A}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:linear-gradient(90deg,#0A8CFF,#1557D6);box-shadow:0 0 22px rgba(10,140,255,.45)}
[data-testid="stSidebar"] [role="radiogroup"] p{font-weight:700;color:#fff}
.stButton>button,.stDownloadButton>button{background:linear-gradient(100deg,#0A8CFF,#2563EB);border:1px solid #46AEFF;border-radius:12px;min-height:3rem;font-weight:700}
.stButton>button p,.stDownloadButton>button p{color:#fff}
.stButton>button:hover,.stDownloadButton>button:hover{box-shadow:0 0 22px rgba(10,140,255,.6);border-color:#9AD6FF}
[data-testid="stFileUploader"] section{background:#0D1C35;border:1px dashed #3B82C4;border-radius:16px;padding:28px}
[data-testid="stFileUploader"] section button{background:#163A6B;color:#fff}
[data-testid="stFileUploader"] small,[data-testid="stFileUploader"] span{color:#B7C9E2}
.hero{border:1px solid #2464A8;border-radius:20px;padding:46px 42px;margin-bottom:18px;background-size:cover;background-position:center right;box-shadow:0 0 35px rgba(10,140,255,.18)}
.hero .title{font-size:clamp(2.1rem,4.5vw,4rem);font-weight:700;line-height:1.1}
.hero .title span{color:#25B8FF!important}
.hero .tag{font-size:1.35rem;font-style:italic;margin:8px 0}
.hero p{max-width:520px}
.panel{background:linear-gradient(140deg,#10254A,#0A162C 70%);border:1px solid var(--c,#245A99);border-radius:16px;padding:20px 22px;margin-bottom:14px;box-shadow:inset 0 0 30px rgba(20,100,220,.12),0 0 16px rgba(20,120,255,.12)}
.big{font-size:2.2rem;font-weight:700;line-height:1.2}
.muted{color:#9FB3CF;font-size:.85rem}
.thumb{background:#0B1930;border:1px solid #284B78;border-radius:12px;overflow:hidden;text-align:center;margin-bottom:14px}
.thumb img,.thumb .none{width:100%;aspect-ratio:4/3;object-fit:cover;display:grid;place-items:center;color:#7F95B4;font-size:.75rem}
.thumb b{display:block;padding:9px;font-size:.88rem}
.ring{width:140px;height:140px;border-radius:50%;margin:auto;display:grid;place-items:center;background:conic-gradient(#19B5FF 91%,#17335C 0);box-shadow:0 0 25px rgba(25,181,255,.35)}
.ring div{width:112px;height:112px;border-radius:50%;background:#0B1830;display:grid;place-items:center}
.bar{height:8px;background:#172C4B;border-radius:8px;margin:4px 0 11px}
.bar i{display:block;height:100%;border-radius:8px;background:linear-gradient(90deg,#1677FF,#3DD6FF)}
.row{display:flex;justify-content:space-between;font-size:.88rem}
.flow{display:flex;flex-wrap:wrap;gap:10px;align-items:stretch;margin-bottom:12px}
.flow div{flex:1;min-width:118px;text-align:center;padding:18px 8px;border-radius:12px;background:#0F2344;border:1px solid #2F6FB5;border-bottom:4px solid #19B5FF}
</style>""")


# ---------- model, state, data ----------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("metalguard_model.keras")


try:
    model = load_model()
except Exception as error:
    st.error("The trained model could not be loaded. Check that metalguard_model.keras is in the project folder.")
    st.caption(str(error))
    st.stop()

st.session_state.setdefault("prediction_history", [])
st.session_state.setdefault("results", [])
st.session_state.setdefault("page", "Dashboard")


@st.cache_data
def find_samples():
    """Find one dataset image per class by folder name or file name."""
    found = {}
    skip = {"venv", ".venv", "env", ".git", "__pycache__", "site-packages", "node_modules", "assets"}
    for root, dirs, files in os.walk(APP_DIR):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        folder = os.path.basename(root).lower()
        for name in sorted(files):
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                for cls in CLASS_NAMES:
                    if cls not in found and (folder == cls or name.lower().startswith(cls + "_")):
                        found[cls] = os.path.join(root, name)
        if len(found) == len(CLASS_NAMES):
            break
    return found


@st.cache_data
def data_uri(path):
    buffer = io.BytesIO()
    image = Image.open(path).convert("RGB")
    image.thumbnail((1600, 1600))
    image.save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def display_prediction(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    image = image.resize((128, 128))
    image_array = np.expand_dims(np.array(image), axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(probabilities[predicted_index]) * 100
    display_name = DISPLAY_NAMES[predicted_class]
    current_time = datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")

    st.session_state.prediction_history.append({
        "Image": uploaded_file.name,
        "Defect": display_name,
        "Confidence": round(confidence, 2),
        "Date & Time": current_time
    })
    return probabilities, display_name, confidence, current_time


# ---------- page elements ----------
def go(page):
    st.session_state.page = page


def hero(title, text, tag=""):
    local = os.path.join(APP_DIR, "assets", "hero.jpg")
    url = data_uri(local) if os.path.exists(local) else (
        "https://images.unsplash.com/photo-1567789884554-0b844b597180?auto=format&fit=crop&w=1800&q=85")
    tag_html = f'<div class="tag">{tag}</div>' if tag else ""
    html_block(f'<div class="hero" style="background-image:linear-gradient(90deg,#071226 30%,rgba(7,18,38,.75) 55%,rgba(7,18,38,.1)),url({url})">'
               f'<div class="title">{title}</div>{tag_html}<p>{text}</p></div>')


def stats(items):
    colors = ["#1E90FF", "#20C9A6", "#A855F7", "#F59E0B"]
    for column, color, (label, value, note) in zip(st.columns(len(items)), colors, items):
        with column:
            html_block(f'<div class="panel" style="--c:{color}"><div class="muted">{label}</div>'
                       f'<div class="big">{value}</div><div class="muted">{note}</div></div>')


def gallery(detailed=False):
    samples = find_samples()
    columns = st.columns(3 if detailed else 6)
    for index, cls in enumerate(CLASS_NAMES):
        picture = '<div class="none">No sample found</div>'
        if cls in samples:
            try:
                picture = f'<img src="{data_uri(samples[cls])}" alt="{DISPLAY_NAMES[cls]}">'
            except OSError:
                pass
        note = f'<p class="muted" style="padding:0 12px">{DESCRIPTIONS[cls]}</p>' if detailed else ""
        with columns[index % len(columns)]:
            html_block(f'<div class="thumb">{picture}<b>{DISPLAY_NAMES[cls]}</b>{note}</div>')


def accuracy_ring():
    html_block('<div class="panel" style="text-align:center"><div class="ring"><div class="big">91%</div></div>'
               '<p style="margin-top:12px">Validation accuracy<br><span class="muted">Recorded evaluation</span></p></div>')


def themed(chart):
    chart = chart.properties(height=300, background="#0B1830").configure_view(strokeWidth=0).configure_axis(
        labelColor="#C5D5EC", titleColor="#C5D5EC", gridColor="#1B3356").configure_legend(
        labelColor="#C5D5EC", titleColor="#C5D5EC")
    st.altair_chart(chart, **WIDE, theme=None)


def csv_button(label, frame, filename):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8"), filename, "text/csv")


# ---------- sidebar and top bar ----------
with st.sidebar:
    html_block('<div style="text-align:center;padding-bottom:18px"><div style="font-size:3.2rem">🛡️</div>'
               '<div class="title" style="font-size:1.5rem">MetalGuard <span style="color:#25B8FF">AI</span></div>'
               '<div class="muted">Steel Defect Intelligence</div></div>')
    page = st.radio("Navigation", PAGES, key="page", label_visibility="collapsed",
                    format_func=lambda p: f"{ICONS[p]}  {p}")
    html_block('<div class="panel" style="margin-top:28px"><div class="muted">System status</div>'
               '<b style="color:#35E39A">● Model loaded</b><div class="muted">CNN classification engine</div></div>'
               '<p class="muted"><i>Smarter inspection. Stronger steel.</i><br><br>Portfolio project, v1.0</p>')

html_block(f'<div class="row muted" style="margin-bottom:10px"><span>Industrial vision systems</span>'
           f'<span>{datetime.now():%d %b %Y, %I:%M %p} &nbsp; | &nbsp; CNN model</span></div>')

# ---------- pages ----------
if page == "Dashboard":
    hero("MetalGuard <span>AI</span>",
         "AI-powered steel surface defect detection using Convolutional Neural Networks.",
         "See defects before they become failures.")
    st.button("▶  Start inspection", on_click=go, args=("Defect Detection",))
    stats([("Defect categories", "06", "Classification classes"),
           ("Training images", "1,440", "Model training dataset"),
           ("Validation images", "360", "Evaluation dataset")])
    st.subheader("Six defect categories")
    gallery()
    left, right = st.columns(2)
    with left:
        st.subheader("Performance overview")
        ring_col, list_col = st.columns(2)
        with ring_col:
            accuracy_ring()
        with list_col:
            html_block('<div class="panel"><p>✔ Six-class classification</p><p>✔ Batch image analysis</p>'
                       '<p>✔ Per-class confidence</p><p>✔ CSV reporting</p></div>')
    with right:
        st.subheader("Quick actions")
        for label, target in [("☁  Upload images", "Defect Detection"),
                              ("▥  View analytics", "Analytics"),
                              ("ⓘ  About the model", "About Model")]:
            st.button(label, on_click=go, args=(target,), **WIDE)

elif page == "Defect Detection":
    hero("Defect detection", "Upload steel surface images, run the CNN and review each prediction.")
    files = st.file_uploader("Upload inspection images (JPG, JPEG, PNG)",
                             type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    if not files:
        html_block('<div class="panel" style="text-align:center">Add one or more images to begin an inspection.</div>')
    else:
        signature = [(f.name, f.size) for f in files]
        st.subheader(f"Selected images: {len(files)}")
        columns = st.columns(4)
        for index, file in enumerate(files):
            with columns[index % 4]:
                try:
                    st.image(file, caption=file.name, **WIDE)
                except Exception:
                    st.warning(f"Cannot preview {file.name}")

        if st.button("▶  Run AI detection", type="primary", **WIDE):
            st.session_state.results = []
            st.session_state.signature = signature
            progress = st.progress(0)
            for index, file in enumerate(files):
                try:
                    st.session_state.results.append((index, *display_prediction(file)))
                except Exception:
                    st.error(f"Could not process {file.name}. Check that it is a valid JPG or PNG image.")
                progress.progress((index + 1) / len(files))

        # Stored results survive reruns, such as clicking a download button.
        if st.session_state.results and st.session_state.get("signature") == signature:
            st.subheader("Inspection results")
            rows = []
            for index, probabilities, name, confidence, when in st.session_state.results:
                file = files[index]
                image_col, result_col, score_col = st.columns([1, 1.2, 1.8])
                with image_col:
                    st.image(file, **WIDE)
                with result_col:
                    html_block(f'<div class="panel"><div class="muted">{html.escape(file.name)}</div>'
                               f'<div class="big">{name}</div><div class="big" style="color:#35C5FF!important;font-size:3rem">{confidence:.2f}%</div>'
                               f'<div class="muted">Model confidence<br>{when}</div></div>')
                with score_col:
                    bars = "".join(
                        f'<div class="row"><span>{DISPLAY_NAMES[c]}</span><span>{float(p) * 100:.2f}%</span></div>'
                        f'<div class="bar"><i style="width:{float(p) * 100:.2f}%"></i></div>'
                        for c, p in zip(CLASS_NAMES, probabilities))
                    html_block(f'<div class="panel">{bars}</div>')
                rows.append({"Image": file.name, "Predicted Defect": name,
                             "Confidence (%)": round(confidence, 2), "Date & Time": when})
            report = pd.DataFrame(rows)
            st.subheader("Batch summary")
            stats([("Images analysed", len(report), "This batch"),
                   ("Defect types", report["Predicted Defect"].nunique(), "Predicted"),
                   ("Mean confidence", f'{report["Confidence (%)"].mean():.1f}%', "Not an accuracy measure")])
            st.dataframe(report, **WIDE, hide_index=True)
            csv_button("Download batch report (CSV)", report, "metalguard_batch_report.csv")

elif page == "Analytics":
    hero("Inspection analytics", "Dataset distribution and predictions from this session.")
    stats([("Total images", "1,800", "Dataset"), ("Defect categories", "06", "Balanced"),
           ("Images per category", "300", "240 training, 60 validation")])
    st.subheader("Dataset distribution")
    dataset = pd.DataFrame([{"Defect": DISPLAY_NAMES[c], "Split": split, "Images": count}
                            for c in CLASS_NAMES for split, count in [("Training", 240), ("Validation", 60)]])
    themed(alt.Chart(dataset).mark_bar().encode(
        x=alt.X("Defect:N", sort=None, axis=alt.Axis(labelAngle=0), title=None), y="Images:Q",
        color=alt.Color("Split:N", scale=alt.Scale(range=["#168BFF", "#3DE0C0"])), tooltip=list(dataset.columns)))

    st.subheader("Session predictions")
    if not st.session_state.prediction_history:
        st.info("No predictions yet. Run an inspection in Defect Detection to fill this section.")
        st.button("Go to Defect Detection", on_click=go, args=("Defect Detection",))
    else:
        history = pd.DataFrame(st.session_state.prediction_history)
        summary = history.groupby("Defect", as_index=False).agg(
            Predictions=("Image", "count"), Average_confidence=("Confidence", "mean")).round(2)
        stats([("Total predictions", len(history), "This session"),
               ("Different defects", history["Defect"].nunique(), "Predicted")])
        left, right = st.columns(2)
        with left:
            themed(alt.Chart(summary).mark_arc(innerRadius=75).encode(
                theta="Predictions:Q", color="Defect:N", tooltip=list(summary.columns)))
        with right:
            themed(alt.Chart(summary).mark_bar(color="#36BFFA").encode(
                x=alt.X("Average_confidence:Q", title="Average confidence (%)", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("Defect:N", title=None)))
        st.dataframe(summary, **WIDE, hide_index=True)
        st.subheader("Prediction history")
        st.dataframe(history.iloc[::-1], **WIDE, hide_index=True)
        csv_button("Download prediction history (CSV)", history, "metalguard_prediction_history.csv")
        if st.button("Clear prediction history"):
            st.session_state.prediction_history = []
            st.session_state.results = []
            st.rerun()

else:
    hero("Inside MetalGuard AI", "The CNN architecture, dataset and defect categories behind this project.")
    left, right = st.columns([1, 2])
    with left:
        accuracy_ring()
    with right:
        stats([("Output classes", "06", "Steel defects"), ("Input size", "128 × 128", "RGB image")])
        html_block('<div class="panel"><b>NEU steel surface defect dataset</b><p>1,800 images: 1,440 for training and '
                   '360 for validation. Six balanced categories.</p><b>Image preparation</b><p>RGB conversion and resize '
                   'to 128 × 128. The model\'s rescaling layer normalizes pixel values.</p></div>')
    st.subheader("CNN architecture")
    layers = [("Input", "128 × 128 × 3"), ("Rescaling", "Normalization"), ("Conv2D", "32 filters"),
              ("Max pool", "Downsample"), ("Conv2D", "64 filters"), ("Max pool", "Downsample"),
              ("Flatten", "Feature vector"), ("Dense", "6 classes")]
    html_block('<div class="flow">' + "".join(
        f'<div><b>{name}</b><br><span class="muted">{detail}</span></div>' for name, detail in layers) + "</div>")
    st.subheader("Six defect categories")
    gallery(detailed=True)

html_block('<p class="muted" style="text-align:center;margin-top:35px">MetalGuard AI: deep learning based '
           'steel surface defect classification</p>')
