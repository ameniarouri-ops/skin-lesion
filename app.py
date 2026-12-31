import os
import streamlit as st
import torch
from PIL import Image
from train import EVAL, build
st.set_page_config(page_title="Skin Image ML Demo",page_icon="🔬")
st.title("Skin-lesion image classification — research demo")
st.error("NOT A MEDICAL DEVICE. Do not upload a personal skin photo or use this output to assess a lesion. It cannot diagnose or rule out cancer. Consult a qualified dermatologist for any concern.")
st.write("This interface runs a model trained on labelled dermoscopic research images. It is intended only for controlled educational demonstrations.")
model_path="model.pt"
if not os.path.exists(model_path):
    st.warning("No trained model found. Prepare the dataset and run python train.py data first.")
else:
    uploaded=st.file_uploader("Choose a sample dermoscopic dataset image",type=["jpg","jpeg","png"])
    if uploaded:
        try:
            model=build(); model.load_state_dict(torch.load(model_path,map_location="cpu",weights_only=True)); model.eval()
            image=Image.open(uploaded).convert("RGB"); st.image(image,caption="Uploaded research image",width=320)
            with torch.no_grad(): score=torch.sigmoid(model(EVAL(image)[None])).item()
            st.metric("Model score for malignant-labelled class",f"{score:.3f}")
            st.caption("A model score, not a calibrated probability and not a medical assessment. Performance depends on the training dataset and image acquisition conditions.")
        except Exception as exc: st.error(f"Could not load model or image: {exc}")
