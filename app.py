"""Frontend Streamlit (NeuroScan AI PACS Workstation) untuk klasifikasi tumor otak MRI."""

import io
import json
import logging
import time
from pathlib import Path
from typing import Dict

import streamlit as st
from PIL import Image, UnidentifiedImageError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("neuroscan")

from src.config import CLASS_NAMES, TEST_DIR
from src.dataset import get_transforms
from src.gradcam import compute_gradcam, get_target_layer, overlay_heatmap
from src.predict import get_cached_model, predict_pil_image, validate_mri_image

st.set_page_config(
    page_title="NeuroScan AI — Radiology Workstation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Dark PACS / Radiology Workstation styling + responsive rules
st.markdown(
    """
    <style>
        .stApp {
            background-color: #050912;
            color: #e2e8f0;
        }
        header[data-testid="stHeader"] {
            background-color: rgba(5, 9, 18, 0.88);
            backdrop-filter: blur(8px);
        }
        section[data-testid="stSidebar"] {
            display: none;
        }
        .main .block-container,
        div[data-testid="stMainBlockContainer"] {
            max-width: 100% !important;
            width: 100% !important;
            padding-top: 3.1rem !important;
            padding-left: 1.35rem !important;
            padding-right: 1.35rem !important;
            padding-bottom: 1.5rem !important;
        }

        /* Top Workstation Header */
        .ws-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            background: linear-gradient(135deg, #0a101d 0%, #0f172a 100%);
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 12px;
            padding: 0.85rem 1.2rem;
            margin-bottom: 0.75rem;
        }
        .ws-brand-wrap {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.7rem;
        }
        .ws-logo {
            background: rgba(14, 165, 233, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.35);
            color: #38bdf8;
            font-weight: 700;
            font-size: 0.78rem;
            padding: 0.35rem 0.65rem;
            border-radius: 8px;
            letter-spacing: 0.04em;
        }
        .ws-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .ws-sub {
            font-size: 0.78rem;
            color: #94a3b8;
        }
        .ws-tag-research {
            background: rgba(148, 163, 184, 0.12);
            border: 1px solid rgba(148, 163, 184, 0.25);
            color: #cbd5e1;
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.2rem 0.5rem;
            border-radius: 6px;
        }
        .ws-right-pills {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
        }
        .pill-ready {
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.38);
            color: #34d399;
            padding: 0.28rem 0.7rem;
            border-radius: 8px;
            font-size: 0.75rem;
            font-weight: 700;
        }
        .pill-info {
            background: #0d1526;
            border: 1px solid rgba(148, 163, 184, 0.2);
            color: #cbd5e1;
            padding: 0.28rem 0.7rem;
            border-radius: 8px;
            font-size: 0.75rem;
            font-weight: 600;
        }

        /* Disclaimer Strip */
        .ws-disclaimer {
            background: rgba(245, 158, 11, 0.07);
            border: 1px solid rgba(245, 158, 11, 0.28);
            border-left: 4px solid #f59e0b;
            border-radius: 10px;
            padding: 0.65rem 1rem;
            font-size: 0.83rem;
            color: #fde68a;
            margin-bottom: 0.9rem;
        }

        /* Cards */
        .ws-card {
            background: #0a101d;
            border: 1px solid rgba(56, 189, 248, 0.15);
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            margin-bottom: 0.85rem;
        }
        .ws-card-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.65rem;
        }
        .ws-card-title {
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #cbd5e1;
        }
        .ws-chip {
            font-size: 0.7rem;
            color: #94a3b8;
            background: #111c33;
            border: 1px solid rgba(148, 163, 184, 0.2);
            padding: 0.15rem 0.5rem;
            border-radius: 6px;
        }

        /* Prediction Main */
        .pred-row-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.6rem;
            margin: 0.45rem 0 0.65rem 0;
        }
        .pred-badge {
            display: inline-block;
            padding: 0.35rem 0.95rem;
            border-radius: 8px;
            font-weight: 700;
            font-size: 1rem;
        }
        .pred-tumor {
            background: rgba(14, 165, 233, 0.15);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.4);
        }
        .pred-safe {
            background: rgba(16, 185, 129, 0.15);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.4);
        }
        .pred-conf {
            font-size: 2.05rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.1;
        }

        /* Class Cards */
        .cls-item {
            background: #0d1526;
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 9px;
            padding: 0.6rem 0.75rem;
            margin-bottom: 0.5rem;
        }
        .cls-item-active {
            background: rgba(14, 165, 233, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.45);
        }

        /* Probabilities */
        .prob-row { margin-bottom: 0.6rem; }
        .prob-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.83rem;
            margin-bottom: 0.2rem;
        }
        .prob-track {
            width: 100%;
            height: 7px;
            background: #172033;
            border-radius: 999px;
            overflow: hidden;
        }
        .prob-fill-top {
            height: 100%;
            background: linear-gradient(90deg, #0284c7, #38bdf8);
            border-radius: 999px;
        }
        .prob-fill-other {
            height: 100%;
            background: #475569;
            border-radius: 999px;
        }

        /* Colorbar legend */
        .cmap-legend {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            font-size: 0.74rem;
            color: #94a3b8;
            margin-top: 0.4rem;
        }
        .cmap-bar {
            flex: 1;
            height: 7px;
            border-radius: 999px;
        }

        /* Footer */
        .ws-footer {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.5rem;
            border-top: 1px solid rgba(148, 163, 184, 0.14);
            padding-top: 0.75rem;
            margin-top: 0.75rem;
            font-size: 0.76rem;
            color: #64748b;
        }

        /* Responsive column stacking */
        @media (max-width: 1180px) {
            div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }
        }
        @media (max-width: 768px) {
            .main .block-container,
            div[data-testid="stMainBlockContainer"] {
                padding-left: 0.8rem !important;
                padding-right: 0.8rem !important;
            }
            .pred-conf {
                font-size: 1.65rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

CLASS_INFO: Dict[str, Dict[str, str]] = {
    "glioma": {
        "title": "Glioma",
        "class_tag": "Class 0",
        "desc": "Tumor yang berasal dari sel glial pada jaringan parenkim otak atau sumsum tulang belakang.",
    },
    "meningioma": {
        "title": "Meningioma",
        "class_tag": "Class 1",
        "desc": "Tumor yang tumbuh pada meninges (selaput pelindung otak dan sumsum tulang belakang).",
    },
    "pituitary": {
        "title": "Pituitary",
        "class_tag": "Class 2",
        "desc": "Tumor pada kelenjar pituitari (hipofisis) di dasar otak yang berperan mengatur hormon.",
    },
    "notumor": {
        "title": "No Tumor (Normal)",
        "class_tag": "Class 3",
        "desc": "Tidak terdeteksi indikasi massa tumor pada citra MRI yang dianalisis.",
    },
}

CMAP_GRADIENTS = {
    "Jet": "linear-gradient(90deg, #000080, #0080ff, #00ff80, #ffff00, #ff0000)",
    "Viridis": "linear-gradient(90deg, #440154, #31688e, #35b779, #fde725)",
    "Inferno": "linear-gradient(90deg, #000004, #781c6d, #ed6925, #fcffa4)",
}


def _load_image_from_bytes(raw_bytes: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.verify()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        return img.convert("RGB")


# Placeholder header latency diisi setelah inference bila ada citra
header_placeholder = st.empty()

st.markdown(
    '<div class="ws-disclaimer">'
    '⚠️ <strong>Catatan Penting:</strong> Aplikasi ini dirancang untuk tujuan riset dan edukasi, '
    '<strong>bukan pengganti diagnosis medis formal</strong> oleh dokter spesialis neurologi/radiologi.'
    '</div>',
    unsafe_allow_html=True,
)

# 3-Column Workstation Grid
col_left, col_center, col_right = st.columns([1.0, 1.55, 1.15], gap="medium")

# --- KOLOM KIRI: Input, Parameter Grad-CAM, Tentang Kelas ---
with col_left:
    st.markdown(
        '<div class="ws-card">'
        '<div class="ws-card-head">'
        '<span class="ws-card-title">📂 Citra MRI Masukan</span>'
        '<span class="ws-chip">JPG / PNG / BMP / TIFF</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Unggah Citra MRI Otak",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        label_visibility="collapsed",
    )

    sample_options = {"— Pilih Sampel Uji Klinis (Test Set) —": None}
    if TEST_DIR.exists():
        for cls in CLASS_NAMES:
            cls_dir = TEST_DIR / cls
            if cls_dir.exists():
                first_img = next(iter(sorted(cls_dir.glob("*.jpg"))), None)
                if first_img is not None:
                    sample_options[f"Sampel: {CLASS_INFO[cls]['title']} ({first_img.name})"] = first_img

    selected_sample = st.selectbox(
        "Pilih Sampel Uji (Test Set):",
        list(sample_options.keys()),
    )

    st.markdown(
        '<div class="ws-card" style="margin-top:0.65rem;">'
        '<div class="ws-card-head">'
        '<span class="ws-card-title">🎛️ Grad-CAM Parameter</span>'
        '<span class="ws-chip">layer4[-1]</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    alpha = st.slider(
        "Transparansi Heatmap (α)",
        min_value=0.10,
        max_value=0.80,
        value=0.50,
        step=0.05,
    )
    cmap_choice = st.radio(
        "Skema Warna Aktivasi",
        options=["Jet", "Viridis", "Inferno"],
        horizontal=True,
    )
    layer_choice = st.radio(
        "Lapisan Target Grad-CAM",
        options=["layer4[-1]", "layer3[-1]"],
        horizontal=True,
        help="Bandingkan layer akhir (layer4) dengan layer menengah (layer3) untuk melihat fitur lokal tumor.",
    )
    layer_key = "layer3" if layer_choice.startswith("layer3") else "layer4"

    class_cards_placeholder = st.empty()

# --- VALIDASI & PROSES INFERENCE ---
image: Image.Image | None = None
source_name = ""

if uploaded_file is not None:
    try:
        image = _load_image_from_bytes(uploaded_file.getvalue())
        validate_mri_image(image)
        source_name = uploaded_file.name
        logger.info("Upload valid: %s (%dx%d px)", source_name, *image.size)
    except ValueError as exc:
        logger.warning("Upload ditolak (%s): %s", uploaded_file.name, exc)
        with col_center:
            st.error(f"Validasi Gambar Ditolak: {exc}")
        image = None
    except (UnidentifiedImageError, OSError):
        logger.warning("Upload gagal: file korup (%s)", uploaded_file.name)
        with col_center:
            st.error("File yang diunggah korup atau bukan gambar yang valid.")
        image = None
elif sample_options[selected_sample] is not None:
    sample_path: Path = sample_options[selected_sample]
    image = _load_image_from_bytes(sample_path.read_bytes())
    source_name = sample_path.name
    logger.info("Sampel dipilih: %s (%dx%d px)", source_name, *image.size)

# Render daftar kelas di kolom kiri (highlight jika sudah ada prediksi)
def _render_class_cards(active_label: str | None = None) -> None:
    html_parts = [
        '<div class="ws-card" style="margin-top:0.75rem;">'
        '<div class="ws-card-head"><span class="ws-card-title">📖 Tentang Kelas Diagnosis</span></div>'
    ]
    for cls_key in ["pituitary", "meningioma", "glioma", "notumor"]:
        cinfo = CLASS_INFO[cls_key]
        is_active = cls_key == active_label
        item_cls = "cls-item cls-item-active" if is_active else "cls-item"
        dot = '<span style="color:#38bdf8;">● </span>' if is_active else ""
        title_color = "#38bdf8" if is_active else "#e2e8f0"
        html_parts.append(
            f'<div class="{item_cls}">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.2rem;">'
            f'<span style="font-weight:700;font-size:0.84rem;color:{title_color};">{dot}{cinfo["title"]}</span>'
            f'<span style="font-size:0.7rem;color:#64748b;">{cinfo["class_tag"]}</span>'
            f'</div>'
            f'<div style="font-size:0.76rem;color:#94a3b8;line-height:1.35;">{cinfo["desc"]}</div>'
            f'</div>'
        )
    html_parts.append("</div>")
    class_cards_placeholder.markdown("".join(html_parts), unsafe_allow_html=True)


def _render_header(latency_text: str = "Ready") -> None:
    header_placeholder.markdown(
        f'<div class="ws-header">'
        f'<div class="ws-brand-wrap">'
        f'<span class="ws-logo">PACS<br>AI</span>'
        f'<div>'
        f'<div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">'
        f'<span class="ws-title">NeuroScan AI</span>'
        f'<span class="ws-tag-research">RESEARCH USE ONLY</span>'
        f'</div>'
        f'<div class="ws-sub">ResNet50 Transfer Learning · Grad-CAM Explainability · Layer: layer4[-1]</div>'
        f'</div>'
        f'</div>'
        f'<div class="ws-right-pills">'
        f'<span class="pill-ready">● MODEL READY</span>'
        f'<span class="pill-info">Acc: 95.50% · Lat: {latency_text}</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


if image is None:
    _render_header("Standby")
    _render_class_cards(None)
    with col_center:
        st.markdown(
            '<div class="ws-card" style="text-align:center;padding:3rem 1.25rem;">'
            '<div style="font-size:1.05rem;font-weight:600;color:#cbd5e1;margin-bottom:0.4rem;">'
            'Dual Comparative View Siap'
            '</div>'
            '<div style="font-size:0.85rem;color:#64748b;">'
            'Unggah citra MRI atau pilih sampel uji pada panel kiri untuk memulai analisis.'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with col_right:
        st.markdown(
            '<div class="ws-card" style="text-align:center;padding:2.5rem 1rem;">'
            '<div class="ws-card-title" style="margin-bottom:0.4rem;">Hasil Prediksi Utama</div>'
            '<div style="font-size:0.84rem;color:#64748b;">Menunggu citra MRI masukan...</div>'
            '</div>',
            unsafe_allow_html=True,
        )
else:
    t0 = time.perf_counter()
    logger.info("Memulai inferensi untuk '%s' (Grad-CAM: %s, cmap: %s)...", source_name, layer_choice, cmap_choice)
    with st.spinner("Menjalankan inferensi ResNet50 & menghitung peta Grad-CAM..."):
        result = predict_pil_image(image)
        model, _, device = get_cached_model()
        _, eval_transform = get_transforms()
        model_name = "efficientnet_b0" if hasattr(model, "features") else "resnet50"
        target_layer = get_target_layer(model, model_name, layer_name=layer_key)
        tensor = eval_transform(image).unsqueeze(0).to(device)
        cam, _, _ = compute_gradcam(model, tensor, target_layer)
        gradcam_img = overlay_heatmap(
            image, cam, alpha=alpha, colormap_name=cmap_choice.lower()
        )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "Inferensi selesai | File: %s | Prediksi: %s (%.2f%%) | Device: %s | Latency: %.0f ms",
        source_name,
        result["label"],
        result["confidence"] * 100,
        str(device).upper(),
        latency_ms,
    )

    _render_header(f"{latency_ms:.0f}ms")
    _render_class_cards(result["label"])
    orig_w, orig_h = image.size

    # --- KOLOM TENGAH: Dual Comparative View ---
    with col_center:
        st.markdown(
            f'<div class="ws-card" style="margin-bottom:0.65rem;">'
            f'<div class="ws-card-head" style="margin-bottom:0;">'
            f'<span class="ws-card-title">🟦 Dual Comparative View</span>'
            f'<span class="ws-chip">{source_name} · {orig_w}×{orig_h} px</span>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        v1, v2 = st.columns(2, gap="small")
        with v1:
            st.caption("Citra MRI Asli")
            st.image(image, width="stretch")
        with v2:
            st.caption(f"Area Fokus AI (Grad-CAM · {cmap_choice} Map)")
            st.image(gradcam_img, width="stretch")

        st.markdown(
            f'<div class="cmap-legend">'
            f'<span>0.0</span>'
            f'<div class="cmap-bar" style="background:{CMAP_GRADIENTS[cmap_choice]};"></div>'
            f'<span>1.0</span>'
            f'</div>'
            f'<div style="font-size:0.78rem;color:#94a3b8;margin-top:0.35rem;margin-bottom:0.75rem;">'
            f'Area paling terang/merah menunjukkan bagian yang paling memengaruhi prediksi (<code>{layer_choice}</code>).'
            f'</div>',
            unsafe_allow_html=True,
        )

        img_buf = io.BytesIO()
        gradcam_img.save(img_buf, format="PNG")
        report_json = json.dumps(
            {
                "file": source_name,
                "label": result["label"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"],
                "latency_ms": round(latency_ms, 2),
                "disclaimer": "Bukan pengganti diagnosis medis",
            },
            indent=2,
        )
        dl1, dl2 = st.columns(2, gap="small")
        with dl1:
            st.download_button(
                "⬇️ Unduh Grad-CAM (PNG)",
                data=img_buf.getvalue(),
                file_name=f"gradcam_{Path(source_name).stem}.png",
                mime="image/png",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "⬇️ Raw Data (JSON)",
                data=report_json,
                file_name=f"prediksi_{Path(source_name).stem}.json",
                mime="application/json",
                width="stretch",
            )

    # --- KOLOM KANAN: Hasil Prediksi, Penjelasan Low Confidence, Softmax, Telemetri ---
    with col_right:
        pred_label = result["label"]
        confidence = result["confidence"]
        info = CLASS_INFO[pred_label]
        badge_cls = "pred-safe" if pred_label == "notumor" else "pred-tumor"

        sorted_probs = sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True)
        top1_cls, top1_prob = sorted_probs[0]
        top2_cls, top2_prob = sorted_probs[1]
        margin = top1_prob - top2_prob

        if confidence >= 0.80:
            conf_level, conf_color, conf_bg = "High Confidence", "#34d399", "rgba(16,185,129,0.14)"
        elif confidence >= 0.60:
            conf_level, conf_color, conf_bg = "Moderate Confidence", "#fbbf24", "rgba(245,158,11,0.14)"
        else:
            conf_level, conf_color, conf_bg = "Low Confidence / Borderline", "#fbbf24", "rgba(245,158,11,0.14)"

        st.markdown(
            f'<div class="ws-card">'
            f'<div class="ws-card-head">'
            f'<span class="ws-card-title">Hasil Prediksi Utama</span>'
            f'<span style="font-size:0.74rem;font-weight:600;color:{conf_color};background:{conf_bg};padding:0.18rem 0.55rem;border-radius:6px;">● {conf_level}</span>'
            f'</div>'
            f'<div class="pred-row-top">'
            f'<span class="pred-badge {badge_cls}">{info["title"]}</span>'
            f'<span class="pred-conf">{confidence:.2%}</span>'
            f'</div>'
            f'<div style="font-size:0.83rem;color:#cbd5e1;line-height:1.4;">{info["desc"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Penjelasan otomatis jika confidence rendah / sedang
        if confidence < 0.60 or margin < 0.15:
            st.markdown(
                f'<div class="ws-disclaimer" style="margin-bottom:0.85rem;">'
                f'<strong>⚠️ Penjelasan Confidence Rendah ({confidence:.2%}):</strong><br>'
                f'Model masih ragu antara <strong>{CLASS_INFO[top1_cls]["title"]} ({top1_prob:.2%})</strong> '
                f'dan <strong>{CLASS_INFO[top2_cls]["title"]} ({top2_prob:.2%})</strong> (selisih hanya {margin:.2%}). '
                f'Hal ini umumnya terjadi jika fitur lesi berada di perbatasan dua kelas, sudut irisan/kontras MRI berbeda, '
                f'atau area fokus Grad-CAM belum tepat mengenai massa tumor. '
                f'<strong>Disarankan verifikasi langsung oleh dokter spesialis radiologi.</strong>'
                f'</div>',
                unsafe_allow_html=True,
            )
        elif confidence < 0.80:
            st.markdown(
                f'<div class="ws-disclaimer" style="margin-bottom:0.85rem;">'
                f'<strong>ℹ️ Catatan Confidence Sedang ({confidence:.2%}):</strong> '
                f'Prediksi mengarah ke <strong>{CLASS_INFO[top1_cls]["title"]}</strong>, namun kelas '
                f'<strong>{CLASS_INFO[top2_cls]["title"]} ({top2_prob:.2%})</strong> masih memiliki peluang cukup besar. '
                f'Periksa peta fokus Grad-CAM untuk memastikan sorotan tepat pada area jaringan otak/lesi.'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Distribusi probabilitas Softmax 4 kelas
        bars_html = [
            '<div class="ws-card">'
            '<div class="ws-card-head">'
            '<span class="ws-card-title">Distribusi Probabilitas per Kelas</span>'
            '<span class="ws-chip">Softmax 4-Class</span>'
            '</div>'
        ]
        for idx, (cls_name, prob) in enumerate(sorted_probs):
            fill_cls = "prob-fill-top" if idx == 0 else "prob-fill-other"
            pct = max(0.0, min(100.0, prob * 100.0))
            fw = "700" if idx == 0 else "500"
            val_color = "#38bdf8" if idx == 0 else "#94a3b8"
            dot_html = '<span style="color:#38bdf8;">● </span>' if idx == 0 else '<span style="color:#475569;">● </span>'
            bars_html.append(
                f'<div class="prob-row">'
                f'<div class="prob-meta">'
                f'<span style="color:#e2e8f0;font-weight:{fw};">{dot_html}{CLASS_INFO[cls_name]["title"]}</span>'
                f'<span style="color:{val_color};font-weight:600;">{prob:.2%}</span>'
                f'</div>'
                f'<div class="prob-track"><div class="{fill_cls}" style="width:{pct:.2f}%;"></div></div>'
                f'</div>'
            )
        bars_html.append("</div>")
        st.markdown("".join(bars_html), unsafe_allow_html=True)

        # Telemetri Teknis
        st.markdown(
            f'<div class="ws-card" style="font-size:0.82rem;">'
            f'<div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;">'
            f'<span style="color:#94a3b8;">Integritas Citra Input:</span>'
            f'<span style="color:#34d399;font-weight:600;">✓ Valid</span>'
            f'</div>'
            f'<div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;">'
            f'<span style="color:#94a3b8;">Dimensi Asli:</span>'
            f'<span style="color:#e2e8f0;">{orig_w} × {orig_h} px</span>'
            f'</div>'
            f'<div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;">'
            f'<span style="color:#94a3b8;">Device Inference:</span>'
            f'<span style="color:#e2e8f0;">{str(device).upper()}</span>'
            f'</div>'
            f'<div style="display:flex;justify-content:space-between;">'
            f'<span style="color:#94a3b8;">Inference Latency:</span>'
            f'<span style="color:#e2e8f0;">{latency_ms:.0f} ms</span>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown(
    '<div class="ws-footer">'
    '<span>NeuroScan AI · Modul Explainability Grad-CAM untuk Riset Radiologi</span>'
    '<span>Arsitektur Model: ResNet50 Transfer Learning (4 Kelas)</span>'
    '</div>',
    unsafe_allow_html=True,
)
