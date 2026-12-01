"""
SurfaceGuard AI - Industrial surface defect segmentation (Streamlit version).

Models are downloaded from the Hugging Face Hub at start-up.
Roll No: 24f2007256
"""
import glob
import json
import os

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

torch.set_num_threads(2)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HF_REPO = "luffyisthepirateking/steel-defect-models"
DEVICE = torch.device("cpu")

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = {
    "defect_a": (255, 0, 0),
    "defect_b": (0, 200, 0),
    "defect_c": (0, 120, 255),
    "defect_d": (255, 220, 0),
}
COLOR_NAMES = {"defect_a": "red", "defect_b": "green", "defect_c": "blue", "defect_d": "yellow"}

IMG_H, IMG_W = 128, 800
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

# display name -> (ensemble weight, architecture, encoder, weight file)
MODEL_SPEC = {
    "Model 1: FPN + SE-ResNeXt50": (0.30, "fpn", "se_resnext50_32x4d", "model1_fpn_se_resnext50.pt"),
    "Model 2: U-Net + ConvNeXt-Tiny": (0.30, "unet", "tu-convnext_tiny", "model2_unet_convnext_tiny.pt"),
    "Model 3: U-Net + ConvNeXt-Base": (0.40, "unet", "tu-convnext_base", "model3_unet_convnext_base.pt"),
}


# ---------------------------------------------------------------------------
# Loading (cached so each model is downloaded / built only once)
# ---------------------------------------------------------------------------
def build_model(arch, encoder):
    aux = dict(pooling="avg", dropout=0.2, activation=None, classes=4)
    kwargs = dict(encoder_name=encoder, encoder_weights=None, in_channels=3, classes=4, aux_params=aux)
    return smp.FPN(**kwargs) if arch == "fpn" else smp.Unet(**kwargs)


@st.cache_resource(show_spinner=False)
def load_model(name):
    _, arch, encoder, fname = MODEL_SPEC[name]
    path = hf_hub_download(repo_id=HF_REPO, filename=fname)
    model = build_model(arch, encoder)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(DEVICE).eval()


@st.cache_data
def load_tuned():
    with open(os.path.join(BASE_DIR, "tuned_settings.json")) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Pre / post-processing
# ---------------------------------------------------------------------------
def to_rgb_strip(img):
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.shape[:2] != (IMG_H, IMG_W):
        img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return img


def to_tensor(image):
    image = (image.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0)


def remove_small_blobs(mask, min_area):
    if mask.sum() == 0 or min_area <= 0:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == k] = 1
    return cleaned


def make_mask(prob, cls_score, pixel_thr, min_area, cls_gate, hi_thr=1.01):
    thr = pixel_thr if cls_score >= cls_gate else hi_thr
    if thr > 1.0:
        return np.zeros(prob.shape, dtype=np.uint8)
    return remove_small_blobs((prob > thr).astype(np.uint8), int(min_area))


@torch.no_grad()
def predict_probs(image, selected, use_tta):
    x = to_tensor(image).to(DEVICE)
    views = [(False, False), (True, False), (False, True), (True, True)] if use_tta else [(False, False)]
    total_w = sum(MODEL_SPEC[n][0] for n in selected)

    final_mask, final_cls = 0.0, 0.0
    for name in selected:
        w = MODEL_SPEC[name][0] / total_w  # re-normalise weights over chosen models
        model = load_model(name)
        mask_sum, cls_sum = 0.0, 0.0
        for h_flip, v_flip in views:
            xi = x
            if h_flip:
                xi = torch.flip(xi, dims=[3])
            if v_flip:
                xi = torch.flip(xi, dims=[2])
            mask_logits, cls_logits = model(xi)
            mp = torch.sigmoid(mask_logits.float())
            cp = torch.sigmoid(cls_logits.float())
            if h_flip:
                mp = torch.flip(mp, dims=[3])
            if v_flip:
                mp = torch.flip(mp, dims=[2])
            mask_sum = mask_sum + mp
            cls_sum = cls_sum + cp
        final_mask = final_mask + w * (mask_sum / len(views))
        final_cls = final_cls + w * (cls_sum / len(views))
    return final_mask[0].cpu().numpy(), final_cls[0].cpu().numpy()


def postprocess(probs, cls_scores, tuned):
    masks = {}
    for c, defect in enumerate(DEFECTS):
        s = tuned[defect]
        masks[defect] = make_mask(probs[c], float(cls_scores[c]), s["pixel_thr"],
                                  s["min_area"], s["cls_gate"], s["hi_thr"])
    return masks


def draw_overlay(image, masks, scale=2, alpha=0.55):
    big = cv2.resize(image, (IMG_W * scale, IMG_H * scale), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    for defect in DEFECTS:
        m = cv2.resize(masks[defect], (IMG_W * scale, IMG_H * scale), interpolation=cv2.INTER_NEAREST).astype(bool)
        if m.any():
            color = np.array(COLORS[defect], dtype=np.float32)
            big[m] = (1 - alpha) * big[m] + alpha * color
    return np.clip(big, 0, 255).astype(np.uint8)


def build_summary(masks, cls_scores):
    lines = ["| Defect | Colour | Detected | Defect pixels | Area (%) | Classifier score |",
             "|---|---|---|---|---|---|"]
    found = []
    for c, defect in enumerate(DEFECTS):
        px = int(masks[defect].sum())
        pct = 100.0 * px / (IMG_H * IMG_W)
        if px > 0:
            found.append(defect)
        lines.append(f"| {defect} | {COLOR_NAMES[defect]} | {'Yes' if px > 0 else 'No'} | "
                     f"{px} | {pct:.2f} | {float(cls_scores[c]):.2f} |")
    headline = ("### Result: defect(s) found - " + ", ".join(found)) if found \
        else "### Result: no defects detected (clean strip)"
    return headline + "\n\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="SurfaceGuard AI", layout="wide")
st.title("SurfaceGuard AI - Industrial Surface Defect Segmentation")
st.markdown(
    "Upload a steel strip image (best with the original **800x128** images; other sizes are resized). "
    "Defects: **defect_a = red, defect_b = green, defect_c = blue, defect_d = yellow**."
)

with st.sidebar:
    st.header("Settings")
    selected = st.multiselect(
        "Models to use",
        list(MODEL_SPEC.keys()),
        default=["Model 1: FPN + SE-ResNeXt50", "Model 2: U-Net + ConvNeXt-Tiny"],
        help="The free Streamlit server has limited memory. Using all three may crash the app.",
    )
    use_tta = st.checkbox("Use 4-view flip TTA (slower, more accurate)", value=False)

try:
    tuned = load_tuned()
except FileNotFoundError:
    st.error("tuned_settings.json is missing from the repo. Please upload it next to app.py.")
    st.stop()

source = st.radio("Image source", ["Upload", "Sample image"], horizontal=True)
image = None
if source == "Upload":
    up = st.file_uploader("Input strip image", type=["jpg", "jpeg", "png"])
    if up is not None:
        image = np.array(Image.open(up).convert("RGB"))
else:
    samples = sorted(glob.glob(os.path.join(BASE_DIR, "samples", "*")))
    if samples:
        choice = st.selectbox("Choose a sample", [os.path.basename(p) for p in samples])
        image = np.array(Image.open(os.path.join(BASE_DIR, "samples", choice)).convert("RGB"))
    else:
        st.info("No sample images found in the samples/ folder.")

if image is not None:
    strip = to_rgb_strip(image)
    st.image(strip, caption="Input", use_container_width=True)
    if st.button("Detect defects", type="primary"):
        if not selected:
            st.warning("Select at least one model in the sidebar.")
        else:
            with st.spinner("Loading models and running inference (first run takes longer)..."):
                probs, cls_scores = predict_probs(strip, selected, use_tta)
                masks = postprocess(probs, cls_scores, tuned)
            st.image(draw_overlay(strip, masks), caption="Predicted defects (overlay)",
                     use_container_width=True)
            st.markdown(build_summary(masks, cls_scores))
