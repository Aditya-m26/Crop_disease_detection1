import json

import pandas as pd
from sklearn.model_selection import train_test_split

import config

meta = pd.read_csv(config.CACHE_DIR / "metadata.csv")

# ---------- 1. Keep selected classes + label encoding ----------
class_folders = config.SELECTED_FOLDERS
folder_to_id = {folder: i for i, folder in enumerate(class_folders)}
class_names = [config.FOLDER_TO_LABEL[f] for f in class_folders]

meta = meta[meta["class_folder"].isin(class_folders)].copy()
meta["label"] = meta["class_folder"].map(folder_to_id)

with open(config.MODELS_DIR / "class_names.json", "w", encoding="utf-8") as f:
    json.dump({"class_folders": class_folders, "class_names": class_names}, f, indent=2)

print("Label encoding (index -> display name):")
for i, name in enumerate(class_names):
    print(f"  {i} -> {name}   (folder: {class_folders[i]})")
print(f"Number of classes: {len(class_names)}  <- the output layer must have this many neurons\n")

# ---------- 2. Groups: images that must stay together ----------
meta["group"] = meta["idx"]                      # by default, each image is its own group
merged = 0
for folder, files in config.KEEP_TOGETHER:
    mask = (meta["class_folder"] == folder) & meta["file"].isin(files)
    if mask.sum() > 1:
        meta.loc[mask, "group"] = meta.loc[mask, "idx"].min()
        merged += 1
print(f"Keep-together groups applied to the selected classes: {merged}\n")

# ---------- 3. Stratified split (on groups) ----------
units = meta.groupby("group", as_index=False).agg(label=("label", "first"))

train_u, temp_u = train_test_split(
    units, test_size=1 - config.TRAIN_RATIO,
    stratify=units["label"], random_state=config.SEED)

val_u, test_u = train_test_split(
    temp_u, test_size=config.TEST_RATIO / (config.VAL_RATIO + config.TEST_RATIO),
    stratify=temp_u["label"], random_state=config.SEED)

split_of = {g: "train" for g in train_u["group"]}
split_of.update({g: "val" for g in val_u["group"]})
split_of.update({g: "test" for g in test_u["group"]})
meta["split"] = meta["group"].map(split_of)

# ---------- 4. Safety checks (the script stops if any fails) ----------
assert meta["split"].notna().all(), "some images were not assigned to a split"
assert meta["idx"].is_unique, "duplicate image index"
group_splits = meta.groupby("group")["split"].nunique()
assert (group_splits == 1).all(), "a keep-together group was split across sets"

# ---------- 5. Report + save ----------
table = (pd.crosstab(meta["class_folder"], meta["split"])[["train", "val", "test"]]
         .loc[class_folders])
table.loc["TOTAL"] = table.sum()
print("Images per class in each split:")
print(table.to_string())
print("\nShare of each split:", (table.loc["TOTAL"] / table.loc["TOTAL"].sum()).round(3).to_dict())

out = meta[["idx", "class_folder", "file", "label", "split"]].sort_values("idx")
out.to_csv(config.REPORTS_DIR / "splits.csv", index=False)
print(f"\nSaved: {config.REPORTS_DIR / 'splits.csv'}")
print(f"Saved: {config.MODELS_DIR / 'class_names.json'}")