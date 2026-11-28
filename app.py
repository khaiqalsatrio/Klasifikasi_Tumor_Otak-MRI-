"""Frontend Streamlit modern (dark radiology dashboard) untuk klasifikasi tumor otak MRI."""

import io
import json
from pathlib import Path
from typing import Dict

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.config import TEST_DIR
from src.dataset import get_transforms
from src.gradcam import compute_gradcam, get_target_layer, overlay_heatmap
from src.predict import get_cached_model, predict_pil_image

st.set_page_config(
    page_title="NeuroScan AI — Klasifikasi Tumor Otak MRI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark-mode radiology dashboard styling + responsive rules
st.markdown(
    """
    <style>
        /* Latar belakang utama */
        .stApp {
            background-color: #060b16;
            color: #e2e8f0;
        }
        header[data-testid="stHeader"] {
            background-color: rgba(6, 11, 22, 0.85);
            backdrop-filter: blur(8px);
        }
        section[data-testid="stSidebar"] {
            background-color: #0b1220;
            border-right: 1px solid rgba(56, 189, 248, 0.14);
        }
        .main .block-container,
        div[data-testid="stMainBlockContainer"] {
            max-width: 100% !important;
            width: 100% !important;
            padding-top: 3.25rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
            padding-bottom: 2rem !important;
        }

        /* Header bar */
        .ns-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            background: linear-gradient(135deg, #0b1220 0%, #111c33 100%);
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 14px;
            padding: 1rem 1.35rem;
            margin-bottom: 1rem;
        }
        .ns-brand {
            display: flex;
            flex-direction: column;
            gap: 0.2rem;
        }
        .ns-title-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.55rem;
        }
        .ns-title {
            font-size: 1.3rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .ns-tag {
            background: rgba(6, 182, 212, 0.16);
            color: #22d3ee;
            border: 1px solid rgba(34, 211, 238, 0.35);
            padding: 0.15rem 0.55rem;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .ns-subtitle {
            font-size: 0.85rem;
            color: #94a3b8;
        }
        .ns-status-group {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
        }
        .ns-pill-online {
            background: rgba(16, 185, 129, 0.14);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.35);
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .ns-pill-metric {
            background: rgba(148, 163, 184, 0.1);
            color: #cbd5e1;
            border: 1px solid rgba(148, 163, 184, 0.22);
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }

        /* Disclaimer */
        .ns-disclaimer {
            background: rgba(245, 158, 11, 0.08);
            border: 1px solid rgba(245, 158, 11, 0.32);
            border-left: 4px solid #f59e0b;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            font-size: 0.86rem;
            color: #fde68a;
            margin-bottom: 1rem;
            line-height: 1.45;
        }

        /* Dark cards */
        .ns-card {
            background: #0d1526;
            border: 1px solid rgba(56, 189, 248, 0.15);
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            margin-bottom: 0.9rem;
        }
        .ns-card-label {
            font-size: 0.74rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #94a3b8;
            font-weight: 600;
        }
        .ns-pred-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.6rem;
        }
        .ns-conf-chip {
            font-size: 0.76rem;
            color: #34d399;
            font-weight: 600;
        }
        .ns-badge-tumor {
            display: inline-block;
            background: rgba(244, 63, 94, 0.16);
            color: #fb7185;
            border: 1px solid rgba(244, 63, 94, 0.4);
            padding: 0.3rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 1rem;
            margin-bottom: 0.55rem;
        }
        .ns-badge-safe {
            display: inline-block;
            background: rgba(16, 185, 129, 0.16);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.4);
            padding: 0.3rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 1rem;
            margin-bottom: 0.55rem;
        }
        .ns-conf-value {
            font-size: 2rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.15;
            margin-bottom: 0.45rem;
        }
        .ns-desc {
            font-size: 0.86rem;
            color: #cbd5e1;
            line-height: 1.45;
        }

        /* Sidebar class info cards */
        .sb-class-card {
            background: #111b2e;
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 10px;
            padding: 0.65rem 0.8rem;
            margin-bottom: 0.55rem;
        }
        .sb-class-title {
            font-weight: 700;
            font-size: 0.86rem;
            margin-bottom: 0.2rem;
        }
        .sb-class-desc {
            font-size: 0.78rem;
            color: #94a3b8;
            line-height: 1.35;
        }

        /* Probability bars */
        .prob-row {
            margin-bottom: 0.65rem;
        }
        .prob-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.84rem;
            margin-bottom: 0.22rem;
        }
        .prob-track {
            width: 100%;
            height: 7px;
            background: #1e293b;
            border-radius: 999px;
            overflow: hidden;
        }
        .prob-fill-top {
            height: 100%;
            background: linear-gradient(90deg, #06b6d4, #22d3ee);
            border-radius: 999px;
        }
        .prob-fill-other {
            height: 100%;
            background: #475569;
            border-radius: 999px;
        }

        /* Responsive adjustments */
        @media (max-width: 1100px) {
            div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }
        }
        @media (max-width: 900px) {
            .main .block-container,
            div[data-testid="stMainBlockContainer"] {
                padding-left: 0.9rem !important;
                padding-right: 0.9rem !important;
            }
            .ns-title {
                font-size: 1.1rem;
            }
            .ns-conf-value {
                font-size: 1.6rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

CLASS_INFO: Dict[str, Dict[str, str]] = {
    "glioma": {
        "title": "Glioma",
        "color": "#fb7185",
        "desc": "Tumor yang berasal dari sel glial pada jaringan parenkim otak atau sumsum tulang belakang.",
    },
    "meningioma": {
        "title": "Meningioma",
        "color": "#fbbf24",
        "desc": "Tumor yang tumbuh pada meninges (selaput pelindung otak dan sumsum tulang belakang).",
    },
    "pituitary": {
        "title": "Pituitary",
        "color": "#c084fc",
        "desc": "Tumor pada kelenjar pituitari (hipofisis) di dasar otak yang berperan mengatur hormon.",
    },
    "notumor": {
        "title": "No Tumor (Normal)",
        "color": "#34d399",
        "desc": "Tidak terdeteksi indikasi massa tumor pada citra MRI yang dianalisis.",
    },
}


def _load_image_from_bytes(raw_bytes: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.verify()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        return img.convert("RGB")


# --- Sidebar ---
with st.sidebar:
    st.markdown("### ℹ️ Panduan Singkat Alur Analisis")
    st.markdown(
        """
        1. **Unggah** citra MRI otak (`JPG/PNG/BMP/TIFF`) atau pilih preset contoh.
        2. Sistem memprediksi **4 kategori**: `Glioma`, `Meningioma`, `Pituitary`, `No Tumor`.
        3. **Grad-CAM** menyorot area paling berpengaruh terhadap keputusan model.
        """
    )
    st.divider()
    alpha = st.slider(
        "Transparansi Heatmap Grad-CAM",
        min_value=0.10,
        max_value=0.80,
        value=0.45,
        step=0.05,
    )
    cmap_choice = st.radio(
        "Skema Warna Aktivasi",
        options=["Jet", "Viridis", "Inferno"],
        horizontal=True,
    )
    st.divider()
    st.markdown("### 📋 Tentang Kelas Diagnosis")
    for info in CLASS_INFO.values():
        st.markdown(
            f"""
            <div class="sb-class-card">
                <div class="sb-class-title" style="color:{info['color']};">{info['title']}</div>
                <div class="sb-class-desc">{info['desc']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.divider()
    st.caption("Model Backbone: **ResNet50**  \nTest Accuracy: **95.50%** | Macro AUC: **0.9901**")

# --- Top Header ---
st.markdown(
    """
    <div class="ns-header">
        <div class="ns-brand">
            <div class="ns-title-row">
                <span class="ns-title">🧠 NeuroScan AI</span>
                <span class="ns-tag">ResNet50</span>
                <span class="ns-subtitle">| Deteksi & Klasifikasi Tumor Otak (MRI)</span>
            </div>
            <div class="ns-subtitle">Arsitektur Transfer Learning dengan Explainable AI (Grad-CAM Activation Map)</div>
        </div>
        <div class="ns-status-group">
            <span class="ns-pill-online">● MODEL READY</span>
            <span class="ns-pill-metric">Test Acc: 95.50%</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Layout Utama (Tengah: Input + Dual View | Kanan: Hasil & Probabilitas) ---
center_col, right_col = st.columns([1.45, 1], gap="large")

with center_col:
    st.markdown(
        """
        <div class="ns-disclaimer">
            ⚠️ <strong>Catatan Penting:</strong> Aplikasi ini dirancang untuk tujuan riset dan edukasi,
            <strong>bukan pengganti diagnosis medis formal</strong> oleh dokter spesialis neurologi/radiologi.
        </div>
        """,
        unsafe_allow_html=True,
    )

    up_col, smp_col = st.columns([1.15, 1], gap="medium")
    with up_col:
        uploaded_file = st.file_uploader(
            "Unggah Citra MRI Otak",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            help="Maksimal 10 MB (JPG, PNG, BMP, TIFF).",
        )

    sample_options = {"— Pilih contoh dari Test Set —": None}
    if TEST_DIR.exists():
        for cls in ["glioma", "meningioma", "pituitary", "notumor"]:
            cls_dir = TEST_DIR / cls
            if cls_dir.exists():
                first_img = next(iter(sorted(cls_dir.glob("*.jpg"))), None)
                if first_img is not None:
                    sample_options[f"Contoh: {CLASS_INFO[cls]['title']} ({first_img.name})"] = first_img

    with smp_col:
        selected_sample = st.selectbox("Atau Coba Contoh Cepat", list(sample_options.keys()))

    image: Image.Image | None = None
    source_name = ""

    if uploaded_file is not None:
        try:
            image = _load_image_from_bytes(uploaded_file.getvalue())
            source_name = uploaded_file.name
        except (UnidentifiedImageError, OSError):
            st.error("File yang diunggah korup atau bukan gambar yang valid.")
            st.stop()
    elif sample_options[selected_sample] is not None:
        sample_path: Path = sample_options[selected_sample]
        image = _load_image_from_bytes(sample_path.read_bytes())
        source_name = sample_path.name

    if image is None:
        st.markdown(
            """
            <div class="ns-card" style="text-align:center;padding:2.5rem 1rem;">
                <div style="font-size:1.05rem;font-weight:600;color:#cbd5e1;margin-bottom:0.35rem;">
                    Dual Comparative View Siap
                </div>
                <div style="font-size:0.86rem;color:#64748b;">
                    Unggah citra MRI atau pilih contoh cepat di atas untuk melihat prediksi dan peta fokus Grad-CAM.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.stop()

    with st.spinner("Menganalisis citra MRI & menghitung peta fokus Grad-CAM..."):
        result = predict_pil_image(image)
        model, _, device = get_cached_model()
        _, eval_transform = get_transforms()
        model_name = "efficientnet_b0" if hasattr(model, "features") else "resnet50"
        target_layer = get_target_layer(model, model_name)
        tensor = eval_transform(image).unsqueeze(0).to(device)
        cam, _, _ = compute_gradcam(model, tensor, target_layer)
        gradcam_img = overlay_heatmap(
            image, cam, alpha=alpha, colormap_name=cmap_choice.lower()
        )

    orig_w, orig_h = image.size
    st.markdown(
        f"""
        <div class="ns-card" style="padding:0.75rem 1rem;margin-bottom:0.65rem;">
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.5rem;">
                <span style="font-weight:600;color:#f8fafc;">🖼️ Dual Comparative View</span>
                <span style="font-size:0.8rem;color:#94a3b8;">File: <code>{source_name}</code> | Dimensi: {orig_w} × {orig_h} px</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    view1, view2 = st.columns(2, gap="medium")
    with view1:
        st.caption("Citra MRI Asli")
        st.image(image, use_container_width=True)
    with view2:
        st.caption(f"Area Fokus AI (Grad-CAM · {cmap_choice})")
        st.image(gradcam_img, use_container_width=True)
        st.caption("Area paling terang/merah menunjukkan bagian yang paling memengaruhi prediksi (`layer4[-1]`).")

with right_col:
    pred_label = result["label"]
    confidence = result["confidence"]
    info = CLASS_INFO[pred_label]
    badge_cls = "ns-badge-safe" if pred_label == "notumor" else "ns-badge-tumor"
    conf_level = "High Confidence" if confidence >= 0.80 else ("Moderate" if confidence >= 0.60 else "Low Confidence")

    st.markdown(
        f"""
        <div class="ns-card">
            <div class="ns-pred-header">
                <span class="ns-card-label">Hasil Prediksi Utama</span>
                <span class="ns-conf-chip">● {conf_level}</span>
            </div>
            <span class="{badge_cls}">{info['title']}</span>
            <div class="ns-conf-value">{confidence:.2%}</div>
            <div class="ns-desc">{info['desc']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Distribusi probabilitas dengan progress bar kustom (tanpa indentasi agar tidak dianggap code block)
    sorted_probs = sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True)
    bars_html = ['<div class="ns-card"><div class="ns-card-label" style="margin-bottom:0.75rem;">Distribusi Probabilitas per Kelas</div>']
    for idx, (cls_name, prob) in enumerate(sorted_probs):
        fill_cls = "prob-fill-top" if idx == 0 else "prob-fill-other"
        pct = max(0.0, min(100.0, prob * 100.0))
        fw = "700" if idx == 0 else "500"
        val_color = "#22d3ee" if idx == 0 else "#94a3b8"
        bars_html.append(
            f'<div class="prob-row">'
            f'<div class="prob-meta">'
            f'<span style="color:#e2e8f0;font-weight:{fw};">{CLASS_INFO[cls_name]["title"]}</span>'
            f'<span style="color:{val_color};font-weight:600;">{prob:.2%}</span>'
            f'</div>'
            f'<div class="prob-track"><div class="{fill_cls}" style="width:{pct:.2f}%;"></div></div>'
            f'</div>'
        )
    bars_html.append("</div>")
    st.markdown("".join(bars_html), unsafe_allow_html=True)

    # Ringkasan teknis citra
    st.markdown(
        f"""
        <div class="ns-card" style="font-size:0.84rem;">
            <div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;">
                <span style="color:#94a3b8;">Integritas Citra Input</span>
                <span style="color:#34d399;font-weight:600;">Valid</span>
            </div>
            <div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;">
                <span style="color:#94a3b8;">Dimensi Asli</span>
                <span style="color:#e2e8f0;">{orig_w} × {orig_h} px</span>
            </div>
            <div style="display:flex;justify-content:space-between;">
                <span style="color:#94a3b8;">Device Inference</span>
                <span style="color:#e2e8f0;">{str(device).upper()}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Tombol unduh hasil (fungsional)
    img_buf = io.BytesIO()
    gradcam_img.save(img_buf, format="PNG")
    dl_c1, dl_c2 = st.columns(2)
    with dl_c1:
        st.download_button(
            "⬇️ Unduh Grad-CAM (PNG)",
            data=img_buf.getvalue(),
            file_name=f"gradcam_{Path(source_name).stem}.png",
            mime="image/png",
            use_container_width=True,
        )
    with dl_c2:
        report_json = json.dumps(
            {
                "file": source_name,
                "label": pred_label,
                "confidence": confidence,
                "probabilities": result["probabilities"],
                "disclaimer": "Bukan pengganti diagnosis medis",
            },
            indent=2,
        )
        st.download_button(
            "⬇️ Unduh Hasil (JSON)",
            data=report_json,
            file_name=f"prediksi_{Path(source_name).stem}.json",
            mime="application/json",
            use_container_width=True,
        )
