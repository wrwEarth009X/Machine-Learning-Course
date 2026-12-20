
import os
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
# เรียกดาต้าเซต
DATA_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "features_raw.csv"
)

RESULT_DIR = os.path.join(BASE_DIR, "result")

os.makedirs(RESULT_DIR, exist_ok=True)


# ==========================================
# 2. อ่านข้อมูล EEG
# ==========================================

print("Reading EEG dataset...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"ไม่พบไฟล์ Dataset: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

if df.empty:
    raise ValueError("ไฟล์ Dataset ไม่มีข้อมูล")

print("\nDataset Preview:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)


# ==========================================
# 3. เลือกคอลัมน์ตัวเลข
# ==========================================

print("\nChecking numeric columns...")

X = df.select_dtypes(include="number").copy()

# ตัดคอลัมน์ที่ไม่มีข้อมูลตัวเลขเลย
X = X.dropna(axis=1, how="all")

if X.empty:
    raise ValueError(
        "ไม่พบข้อมูลตัวเลข กรุณาตรวจสอบไฟล์ CSV"
    )

# ตัดคอลัมน์ที่มีค่าเหมือนกันทั้งหมด
X = X.loc[:, X.nunique(dropna=True) > 1]

if X.empty:
    raise ValueError(
        "ไม่พบคอลัมน์ตัวเลขที่มีความแตกต่างของข้อมูล"
    )

# จัดการค่า Infinity
import numpy as np

X = X.replace([np.inf, -np.inf], np.nan)

# ตัดคอลัมน์ที่ไม่มีข้อมูลหลังจัดการ Infinity
X = X.dropna(axis=1, how="all")

# เติมข้อมูลที่หายไปด้วยค่าเฉลี่ย
X = X.fillna(X.mean())

# ตรวจสอบข้อมูลอีกครั้ง
X = X.dropna(axis=1, how="any")

if X.empty:
    raise ValueError("ไม่เหลือคอลัมน์สำหรับการจัดกลุ่ม")

if len(X) < 4:
    raise ValueError("ต้องมีข้อมูลอย่างน้อย 4 แถว")

if X.shape[1] < 2:
    raise ValueError("ต้องมีคอลัมน์ตัวเลขอย่างน้อย 2 คอลัมน์")

print("\nSelected Features:")
print(X.columns.tolist())

print("\nNumber of samples:", len(X))
print("Number of features:", X.shape[1])


# ==========================================
# 4. ปรับมาตรฐานข้อมูล
# ==========================================

print("\nScaling EEG data...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ==========================================
# 5. จัดกลุ่มด้วย K-Means
# ==========================================

print("\nRunning K-Means Clustering...")

N_CLUSTERS = 3

if len(X) <= N_CLUSTERS:
    raise ValueError("จำนวนข้อมูลไม่เพียงพอสำหรับ 3 Clusters")

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

# เพิ่มผล Cluster ลงในข้อมูลเดิม
df["Cluster"] = clusters


# ==========================================
# 6. บันทึกผลลัพธ์ CSV
# ==========================================

result_csv = os.path.join(
    RESULT_DIR,
    "clustering_result.csv"
)

df.to_csv(result_csv, index=False)

print("\nClustering result saved!")


# ==========================================
# 7. ลดมิติข้อมูลด้วย PCA
# ==========================================

print("\nRunning PCA...")

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)


# ==========================================
# 8. สร้างกราฟ Clustering
# ==========================================

print("\nCreating clustering graph...")

plt.figure(figsize=(9, 6))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap="viridis",
    s=70
)

plt.title("EEG Data Clustering using K-Means")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.colorbar(
    scatter,
    label="Cluster"
)

plt.grid(alpha=0.3)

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


# ==========================================
# 9. ประเมินผลโมเดล
# ==========================================

print("\nEvaluating Clustering Model...")

unique_clusters = len(set(clusters))

if unique_clusters >= 2 and unique_clusters < len(X):
    score = silhouette_score(
        X_scaled,
        clusters
    )
else:
    score = None


# ==========================================
# 10. แสดงผลลัพธ์
# ==========================================

print("\n========== RESULTS ==========")

print("Number of data:", len(df))

print("Number of features:", X.shape[1])

print("Number of clusters:", unique_clusters)

if score is not None:
    print("Silhouette Score:", round(score, 3))
else:
    print("Silhouette Score: Cannot calculate")

print("CSV saved:", result_csv)

print("Graph saved:", graph_path)

print("\nClustering completed successfully!")
