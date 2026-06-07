import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  

import pickle
import random
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import faiss
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from transformers import AutoImageProcessor, Dinov2Model
from tqdm import tqdm

BASE_DIR = Path(__file__).parent
TRAIN_DIR = BASE_DIR / "fashion-week-data" / "train"
TEST_DIR = BASE_DIR / "fashion-week-data" / "test"
PREP_TRAIN_DIR = BASE_DIR / "preprocessed" / "train"
PREP_TEST_DIR = BASE_DIR / "preprocessed" / "test"

EMBEDDINGS_PATH = BASE_DIR / "gallery_embeddings.pkl"
FAISS_PATH = BASE_DIR / "gallery.faiss"
QUERY_RESULTS_PATH = BASE_DIR / "query_results.pkl"

MODEL_NAME = "facebook/dinov2-small"  
BATCH_SIZE = 32
TOP_K = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")

def run_bg_removal():
    train_done = len(list(PREP_TRAIN_DIR.glob("*.png"))) if PREP_TRAIN_DIR.exists() else 0
    test_done = len(list(PREP_TEST_DIR.glob("*.png"))) if PREP_TEST_DIR.exists() else 0
    train_total = len(list(TRAIN_DIR.glob("*.jpeg")))
    test_total = len(list(TEST_DIR.glob("*.jpeg")))

    if train_done == train_total and test_done == test_total:
        print(f"  [skip] train: {train_done} preprocessed images already cached.")
        print(f"  [skip] test:  {test_done} preprocessed images already cached.")
        return

    bg_script = BASE_DIR / "bg_remove.py"
    result = subprocess.run(
        [sys.executable, str(bg_script), str(BASE_DIR)],
        env={**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"},
    )
    if result.returncode != 0:
        raise RuntimeError(f"bg_remove.py failed with exit code {result.returncode}")

def visualize_bg_removal(n=4):
    src_images = sorted(TRAIN_DIR.glob("*.jpeg"))
    samples = random.sample(src_images, min(n, len(src_images)))
    _, axes = plt.subplots(n, 2, figsize=(6, n * 3))
    for i, src_path in enumerate(samples):
        dst_path = PREP_TRAIN_DIR / (src_path.stem + ".png")
        axes[i, 0].imshow(Image.open(src_path))
        axes[i, 0].set_title("Original")
        axes[i, 0].axis("off")
        axes[i, 1].imshow(Image.open(dst_path))
        axes[i, 1].set_title("BG Removed")
        axes[i, 1].axis("off")
    plt.suptitle("Background Suppression Samples", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "viz_bg_removal.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved viz_bg_removal.png")

def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = Dinov2Model.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()
    return processor, model

def extract_embeddings(image_paths, processor, model):
    all_embeddings = []
    for i in tqdm(range(0, len(image_paths), BATCH_SIZE), desc="  Extracting embeddings"):
        batch_paths = image_paths[i : i + BATCH_SIZE]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = processor(images=images, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model(**inputs)
        cls_tokens = outputs.last_hidden_state[:, 0, :]
        cls_tokens = F.normalize(cls_tokens, p=2, dim=1)
        all_embeddings.append(cls_tokens.cpu().numpy())
    return np.vstack(all_embeddings).astype(np.float32)

def build_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

def query_single(image_path, index, gallery_paths, processor, model, k=TOP_K):
    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=[img], return_tensors="pt").to(DEVICE)
    with torch.no_grad(): outputs = model(**inputs)
    embedding = outputs.last_hidden_state[:, 0, :]
    embedding = F.normalize(embedding, p=2, dim=1).cpu().numpy().astype(np.float32)
    distances, indices = index.search(embedding, k)
    return [(gallery_paths[idx], float(distances[0][j])) for j, idx in enumerate(indices[0])]

def visualize_retrieval_gallery(query_results, n_queries=5):
    query_paths = list(query_results.keys())
    step = max(1, len(query_paths) // n_queries)
    selected = [query_paths[i * step] for i in range(n_queries)]

    _, axes = plt.subplots(n_queries, TOP_K + 1, figsize=(3 * (TOP_K + 1), 3 * n_queries))
    for row, qpath in enumerate(selected):
        results = query_results[qpath]
        ax = axes[row, 0]
        ax.imshow(Image.open(qpath))
        ax.set_title("Query", fontsize=9, fontweight="bold")
        ax.axis("off")
        for col, (rpath, score) in enumerate(results[:TOP_K]):
            ax = axes[row, col + 1]
            ax.imshow(Image.open(rpath))
            ax.set_title(f"{score:.3f}", fontsize=9)
            ax.axis("off")

    plt.suptitle("Visual Retrieval Gallery — Query + Top-5 Matches", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "viz_retrieval_gallery.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved viz_retrieval_gallery.png")

def visualize_tsne(embeddings, n_clusters=10):
    tsne = TSNE(n_components=2, perplexity=40, n_iter=1000, random_state=42)
    coords = tsne.fit_transform(embeddings)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)

    cluster_centers_2d = np.array([coords[labels == c].mean(axis=0) for c in range(n_clusters)])

    cluster_annotations = {
        int(np.argmax(np.bincount(labels))): "Formal / Evening Wear",
        int(np.argsort(np.bincount(labels))[-2]): "Casual / Streetwear",
        int(np.argsort(np.bincount(labels))[-3]): "Outerwear / Coats",
    }

    _, ax = plt.subplots(figsize=(12, 9))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=8, alpha=0.7)
    plt.colorbar(scatter, ax=ax, label="Cluster")

    for cluster_id, name in cluster_annotations.items():
        cx, cy = cluster_centers_2d[cluster_id]
        ax.annotate(
            name, (cx, cy),
            fontsize=11, fontweight="bold", color="black",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8),
        )

    ax.set_title("Style-Space Discovery — DINOv2 Gallery Embeddings (t-SNE)", fontsize=13, fontweight="bold")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "viz_tsne.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved viz_tsne.png")

def main():
    print("\n[Stage 1] Background Suppression")
    run_bg_removal()
    visualize_bg_removal()

    gallery_prep_paths = sorted(PREP_TRAIN_DIR.glob("*.png"))
    query_prep_paths = sorted(PREP_TEST_DIR.glob("*.png"))

    print("\n[Stage 2] Feature Extraction (DINOv2)")
    if EMBEDDINGS_PATH.exists():
        print(f"  [skip] Loading cached embeddings from {EMBEDDINGS_PATH.name}")
        with open(EMBEDDINGS_PATH, "rb") as f:
            data = pickle.load(f)
        gallery_embeddings = data["embeddings"]
        gallery_paths = data["paths"]
        processor, model = load_model()
    else:
        processor, model = load_model()
        gallery_embeddings = extract_embeddings(gallery_prep_paths, processor, model)
        gallery_paths = gallery_prep_paths
        with open(EMBEDDINGS_PATH, "wb") as f:
            pickle.dump({"embeddings": gallery_embeddings, "paths": gallery_paths}, f)
        print(f"  Saved {EMBEDDINGS_PATH.name} — shape: {gallery_embeddings.shape}")

    print("\n[Stage 3] FAISS Index")
    if FAISS_PATH.exists():
        print(f"  [skip] Loading cached index from {FAISS_PATH.name}")
        index = faiss.read_index(str(FAISS_PATH))
    else:
        index = build_index(gallery_embeddings)
        faiss.write_index(index, str(FAISS_PATH))
        print(f"  Saved {FAISS_PATH.name} — {index.ntotal} vectors indexed")

    print("\n[Stage 4] Querying Test Images")
    if QUERY_RESULTS_PATH.exists():
        print(f"  [skip] Loading cached query results from {QUERY_RESULTS_PATH.name}")
        with open(QUERY_RESULTS_PATH, "rb") as f:
            query_results = pickle.load(f)
    else:
        query_results = {}
        for qpath in tqdm(query_prep_paths, desc="  Querying"):
            query_results[qpath] = query_single(qpath, index, gallery_paths, processor, model)
        with open(QUERY_RESULTS_PATH, "wb") as f:
            pickle.dump(query_results, f)
        print(f"  Saved {QUERY_RESULTS_PATH.name} — {len(query_results)} queries")

    print("\n[Stage 5] Visualizations")
    visualize_retrieval_gallery(query_results)
    visualize_tsne(gallery_embeddings)

    print("\nDone. Output files:")
    for f in [EMBEDDINGS_PATH, FAISS_PATH, QUERY_RESULTS_PATH,
              BASE_DIR / "viz_bg_removal.png",
              BASE_DIR / "viz_retrieval_gallery.png",
              BASE_DIR / "viz_tsne.png"]:
        size = f"{f.stat().st_size / 1e6:.1f} MB" if f.exists() else "missing"
        print(f"  {f.name}: {size}")

if __name__ == "__main__":
    main()
