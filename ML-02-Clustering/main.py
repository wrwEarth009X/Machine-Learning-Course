
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


# ==========================================
# 1. กำหนดตำแหน่งไฟล์
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "features_raw.csv"
)

RESULT_DIR = os.path.join(BASE_DIR, "result")

os.makedirs(RESULT_DIR, exist_ok=True)


# ==========================================
# 2. อ่านข้อมูล EEG จาก Kaggle
# ==========================================

print("================================")
print(" EEG CLUSTERING PROJECT")
print("================================")

print("\nReading EEG dataset...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"ไม่พบไฟล์ Dataset: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

if df.empty:
    raise ValueError("ไฟล์ Dataset ไม่มีข้อมูล")

print("\nDataset Preview:")
print(df.head())

print("\nAll Columns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nDataset Size:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


# ==========================================
# 3. เตรียมข้อมูล EEG (Data Preprocessing)
# ==========================================

print("\n================================")
print(" DATA PREPROCESSING")
print("================================")

# เลือกเฉพาะคอลัมน์ตัวเลข
X = df.select_dtypes(include="number").copy()

# ลบคอลัมน์ที่ไม่มีข้อมูลเลย
X = X.dropna(axis=1, how="all")

if X.empty:
    raise ValueError("ไม่พบคอลัมน์ข้อมูลตัวเลข")

# แทนค่า Infinity ด้วย NaN
X = X.replace([np.inf, -np.inf], np.nan)

# ลบคอลัมน์ที่ไม่มีข้อมูลหลังจัดการ Infinity
X = X.dropna(axis=1, how="all")

# เติมข้อมูลที่หายไปด้วยค่าเฉลี่ย
X = X.fillna(X.mean())

# ลบคอลัมน์ที่ยังมีค่าว่าง
X = X.dropna(axis=1, how="any")

# ลบคอลัมน์ที่มีค่าเหมือนกันทั้งหมด
X = X.loc[:, X.nunique(dropna=True) > 1]

if X.empty:
    raise ValueError("ไม่เหลือข้อมูลสำหรับการจัดกลุ่ม")

if len(X) < 4:
    raise ValueError("ข้อมูลต้องมีอย่างน้อย 4 แถว")

if X.shape[1] < 2:
    raise ValueError("ต้องมีคอลัมน์ตัวเลขอย่างน้อย 2 คอลัมน์")

print("\nSelected EEG Features:")
print(X.columns.tolist())

print("\nNumber of Samples:", len(X))
print("Number of Features:", X.shape[1])


# ==========================================
# 4. ปรับมาตรฐานข้อมูล (StandardScaler)
# ==========================================

print("\n================================")
print(" DATA SCALING")
print("================================")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Scaling completed!")


# ==========================================
# 5. จัดกลุ่มข้อมูลด้วย K-Means
# ==========================================

print("\n================================")
print(" K-MEANS CLUSTERING")
print("================================")

N_CLUSTERS = 3

if len(X) <= N_CLUSTERS:
    raise ValueError(
        "จำนวนข้อมูลไม่เพียงพอสำหรับการแบ่ง 3 กลุ่ม"
    )

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

# เพิ่มหมายเลขกลุ่มลงในข้อมูลเดิม
df["Cluster"] = clusters

print("Clustering completed!")

print("\nNumber of Clusters:", len(set(clusters)))


# ==========================================
# 6. แสดงจำนวนข้อมูลในแต่ละกลุ่ม
# ==========================================

print("\n================================")
print(" CLUSTER SUMMARY")
print("================================")

cluster_counts = pd.Series(clusters).value_counts().sort_index()

for cluster_id, count in cluster_counts.items():
    print(f"Cluster {cluster_id}: {count} samples")


# ==========================================
# 7. บันทึกผลลัพธ์ CSV
# ==========================================

print("\nSaving clustering results...")

result_csv = os.path.join(
    RESULT_DIR,
    "clustering_result.csv"
)

df.to_csv(
    result_csv,
    index=False
)

print("CSV saved:", result_csv)


# ==========================================
# 8. ลดมิติข้อมูลด้วย PCA
# ==========================================

print("\n================================")
print(" PRINCIPAL COMPONENT ANALYSIS")
print("================================")

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

explained_variance = pca.explained_variance_ratio_

print(
    "PCA Explained Variance:",
    round(explained_variance.sum() * 100, 2),
    "%"
)


# ==========================================
# 9. สร้างกราฟแสดงผลการจัดกลุ่ม
# ==========================================

print("\nCreating clustering graph...")

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap="viridis",
    s=50,
    alpha=0.8
)

plt.title(
    "EEG Data Clustering using K-Means",
    fontsize=14
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.colorbar(
    scatter,
    label="Cluster"
)

plt.grid(alpha=0.3)

plt.tight_layout()

graph_path = os.path.join(
    RESULT_DIR,
    "clustering_graph.png"
)

plt.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Graph saved:", graph_path)


# ==========================================
# 10. ประเมินผลด้วย Silhouette Score
# ==========================================

print("\n================================")
print(" MODEL EVALUATION")
print("================================")

unique_clusters = len(set(clusters))

if unique_clusters >= 2 and unique_clusters < len(X):

    score = silhouette_score(
        X_scaled,
        clusters
    )

    print("Silhouette Score:", round(score, 4))

    if score >= 0.5:
        print("Result: Clusters are reasonably separated")

    elif score >= 0.25:
        print("Result: Clusters have moderate separation")

    else:
        print("Result: Clusters may overlap")

else:
    score = None
    print("Cannot calculate Silhouette Score")


# ==========================================
# 11. แสดงผลสรุป
# ==========================================

print("\n================================")
print(" FINAL RESULTS")
print("================================")

print("Dataset:", "features_raw.csv")
print("Number of Samples:", len(X))
print("Number of Features:", X.shape[1])
print("Number of Clusters:", unique_clusters)

if score is not None:
    print("Silhouette Score:", round(score, 4))
else:
    print("Silhouette Score: Not Available")

print("\nOutput Files:")
print("1.", result_csv)
print("2.", graph_path)

print("\n================================")
print(" CLUSTERING COMPLETED!")
print("================================")
