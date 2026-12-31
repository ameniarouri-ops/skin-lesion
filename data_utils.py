"""ISIC-style metadata parsing. Dataset labels and licenses must be checked."""
from pathlib import Path
import pandas as pd
BENIGN={"benign","nevus","naevus","melanocytic nevus","melanocytic nevus (common)","seborrheic keratosis","solar lentigo","lentigo","dermatofibroma","vascular lesion","angioma","actinic keratosis"}
MALIGNANT={"malignant","melanoma","melanoma invasive","basal cell carcinoma","squamous cell carcinoma","squamous cell carcinoma in situ","melanoma in situ","merkel cell carcinoma"}
def _label(row):
    for col in ("benign_malignant","diagnosis_3","diagnosis_2","diagnosis_1","diagnosis"):
        value=row.get(col)
        if pd.isna(value): continue
        v=str(value).strip().lower()
        if v in BENIGN: return 0
        if v in MALIGNANT: return 1
    return None
def load_rows(folder):
    """Return (Path,label,group) rows from metadata.csv and ISIC_ID.jpg files."""
    folder=Path(folder); meta=folder/"metadata.csv"
    if not meta.exists(): raise FileNotFoundError(f"Missing metadata file: {meta}")
    df=pd.read_csv(meta,low_memory=False)
    if "isic_id" not in df.columns: raise ValueError("metadata.csv must contain an isic_id column")
    rows=[]; skipped_label=skipped_image=0
    for row in df.to_dict("records"):
        label=_label(row)
        if label is None: skipped_label+=1; continue
        image=folder/f"{row['isic_id']}.jpg"
        if not image.exists(): image=folder/f"{row['isic_id']}.jpeg"
        if not image.exists(): skipped_image+=1; continue
        group=next((str(row[k]) for k in ("patient_id","lesion_id") if k in row and pd.notna(row[k])),str(row["isic_id"]))
        rows.append((image,label,group))
    if not rows: raise ValueError("No usable labelled images found. Check metadata columns, label mapping and image filenames.")
    print(f"Loaded {len(rows)} images; skipped {skipped_label} unknown labels and {skipped_image} missing images.")
    return rows
