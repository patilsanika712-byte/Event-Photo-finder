import pickle
import numpy as np
import streamlit as st
from deepface import DeepFace

st.set_page_config(page_title="Find Your Event Photos", page_icon="📸")
st.title("📸 Find Your Event Photos")
st.write("Take a clear selfie or upload a photo to find all your pictures from the event.")

@st.cache_resource
def load_index():
    with open("index.pkl", "rb") as f:
        return pickle.load(f)  # List of {"file_id": ..., "url": ..., "embedding": [...]}

def cosine_distance(a, b):
    a, b = np.array(a), np.array(b)
    return 1.0 - float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

index = load_index()
st.info(f"Loaded {len(index)} face(s) from index.pkl")  # <-- Checks if index.pkl has faces

img_file = st.camera_input("Take a selfie") or st.file_uploader("Or upload a photo", type=["jpg", "jpeg", "png"])

if img_file is not None:
    with st.spinner("Searching for your photos..."):
        with open("temp_selfie.jpg", "wb") as f:
            f.write(img_file.getbuffer())

        reps = DeepFace.represent(
            img_path="temp_selfie.jpg",
            model_name="ArcFace",
            detector_backend="retinaface",
            enforce_detection=False,
        )

        if not reps:
            st.warning("No face detected. Try a clearer, front-facing photo.")
        else:
            selfie_emb = reps[0]["embedding"]
            THRESHOLD = 0.85  # Loosened from 0.68 to catch more matches
            matches = {}

            for item in index:
                dist = cosine_distance(selfie_emb, item["embedding"])
                if dist <= THRESHOLD:
                    fid = item["file_id"]
                    if fid not in matches or dist < matches[fid]["dist"]:
                        matches[fid] = {"url": item["url"], "dist": dist}

            sorted_matches = sorted(matches.values(), key=lambda x: x["dist"])

            # 👇 HERE are the exact lines added right above st.success(...)
            if index:
                best_dist = min(cosine_distance(selfie_emb, item["embedding"]) for item in index)
                st.caption(f"Closest distance score: {best_dist:.2f} (matches show if ≤ {THRESHOLD})")

            st.success(f"Found {len(sorted_matches)} photo(s)!")

            cols = st.columns(2)
            for i, m in enumerate(sorted_matches):
                with cols[i % 2]:
                    st.markdown(f"[View / Download Photo {i+1}]({m['url']})")
