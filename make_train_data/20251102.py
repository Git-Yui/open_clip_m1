import os, re, pandas as pd

# === 設定 ===
base_dir = "/take/yui/CLIP/biomed_clip_0930/0929"
output_dir = "/take/yui/CLIP/open_clip_m1/train_data/multiplecaption_20251102"
os.makedirs(output_dir, exist_ok=True)

# === 使用する臓器 (16臓器) ===
organ_dict = {
    "skull": "頭蓋骨", "brain": "脳", "esophagus": "食道", "heart": "心臓",
    "right_lung": "右肺", "left_lung": "左肺", "rib": "肋骨", "spine": "脊椎",
    "liver": "肝臓", "gallbladder": "胆嚢", "stomach": "胃", "spleen": "脾臓",
    "right_kidney": "右腎臓", "left_kidney": "左腎臓",
    "right_femur": "右大腿骨", "left_femur": "左大腿骨"
}

# === 読み飛ばす列 ===
exclude_organs = ["pancreas", "colon", "urinary_bladder", "prostate", "uterus"]

train_cases = ["STS_001", "STS_002", "STS_003", "STS_004", "STS_006", "STS_008",
               "STS_009", "STS_010", "STS_011", "STS_012", "STS_013", "STS_014",
               "STS_015", "STS_016", "STS_018", "STS_020", "STS_022", "STS_024",
               "STS_025", "STS_026", "STS_027", "STS_029", "STS_032", "STS_033",
               "STS_034", "STS_035", "STS_037", "STS_038", "STS_039", "STS_040",
               "STS_042", "STS_043", "STS_044", "STS_045", "STS_046", "STS_047",
               "STS_048", "STS_049", "STS_050", "STS_051"]
val_cases = ["STS_005", "STS_017", "STS_023", "STS_028", "STS_031"]

# === 画像パス生成 ===
def build_image_path(case_name, slice_num):
    png_dir = os.path.join(base_dir, case_name, "ct_png")
    return os.path.join(png_dir, f"{slice_num}.png")

# === 列名の正規化処理 ===
def normalize_name(name):
    name = str(name)
    # クォート、改行、等号、スペースを削除
    name = re.sub(r'["＝=\s\n\r]+', ' ', name)  # 改行、等号、空白を削除（アンダースコアはそのまま）
    return name.strip().lower()

# === データセット作成 ===
def create_dataset(cases, output_csv):
    all_records = []

    for case in cases:
        xlsx_path = os.path.join(base_dir, case, "mylabel.xlsx")
        if not os.path.exists(xlsx_path):
            print(f"⚠️ {xlsx_path} not found, skip.")
            continue

        df = pd.read_excel(xlsx_path, header=0, engine="openpyxl")
        original_cols = df.columns

        # スライス番号列の特定とNaN除去
        slice_col = original_cols[0]
        df = df.dropna(subset=[slice_col]).reset_index(drop=True)

        # === 対象臓器列を抽出 ===
        organ_cols = {}
        for key in organ_dict.keys():
            key_norm = normalize_name(key)
            for col in original_cols:
                norm_col = normalize_name(col)
                # 完全一致ではなく、部分一致で正規化後の名前を探す
                if key_norm in norm_col and not any(ex in norm_col for ex in exclude_organs):
                    organ_cols[key] = col
                    break

        if len(organ_cols) == 0:
            print(f"⚠️ {case}: No matching organ columns found.")
            continue

        # === データ抽出 ===
        sub_df = pd.DataFrame()
        for key, col in organ_cols.items():
            sub_df[key] = df[col].apply(lambda x: 1 if pd.notna(x) and str(x).strip() != "" else 0)

        # 画像パス列追加
        image_paths = [build_image_path(case, s) for s in df[slice_col]]
        sub_df.insert(0, "image_path", image_paths)

        all_records.append(sub_df)

    # === 出力 ===
    if all_records:
        final_df = pd.concat(all_records, ignore_index=True)
        final_df.to_csv(output_csv, index=False)
        print(f"✅ Saved {len(final_df)} samples to {output_csv}")
        print(f"🧩 organs extracted ({len(organ_cols)}): {list(organ_cols.keys())}")
    else:
        print("⚠️ No valid cases found. Nothing saved.")

# === 実行 ===
create_dataset(train_cases, os.path.join(output_dir, "train_data.csv"))
create_dataset(val_cases, os.path.join(output_dir, "validation_data.csv"))