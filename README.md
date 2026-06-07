# Fashion Image Retrieval

A fashion style search engine that retrieves visually similar garments from a gallery using DINOv2 embeddings and FAISS similarity search. Given a query image, the system returns the top-5 most stylistically similar items — matching on silhouette, texture, and garment type rather than colour or metadata.

---

## How it works

1. **Background suppression** — `rembg` (U²-Net) removes backgrounds and composites each garment onto white, so embeddings capture style rather than shooting conditions.
2. **Feature extraction** — DINOv2 (`dinov2_vits14`, ViT-S/14) extracts a 384-dim `[CLS]` token per image, L2-normalized so inner product equals cosine similarity.
3. **Indexing** — All gallery vectors are loaded into a FAISS `IndexFlatIP` index for exact similarity search.
4. **Query** — Each query image goes through the same pipeline and retrieves its top-K most similar gallery items with cosine similarity scores.

---

## Results

| Metric | Mean | Min | Max |
|--------|------|-----|-----|
| Top-1 cosine similarity | 0.767 | 0.468 | 0.892 |
| Top-5 cosine similarity | 0.718 | 0.343 | 0.851 |

### Background Suppression

<img src="figures/viz_bg_removal.png" width="420"/>

### Visual Retrieval Gallery — Query + Top-5 Matches

<img src="figures/viz_retrieval_gallery.png" width="800"/>

### Style-Space Discovery (t-SNE)

<img src="figures/viz_tsne.png" width="700"/>

### Failure Mode Analysis

<img src="figures/viz_failure_analysis.png" width="800"/>

---

## Project structure

```
├── src/
│   ├── fashion_retrieval.ipynb    # Google Colab notebook (main entry point)
│   ├── main.py                    # Local pipeline script
│   └── bg_remove.py               # Background removal worker (subprocess)
├── data/
│   ├── gallery_embeddings.pkl     # DINOv2 embeddings (1943 × 384)
│   ├── gallery.faiss              # FAISS index
│   └── query_results.pkl          # Top-5 results for all queries
├── figures/
│   ├── viz_bg_removal.png
│   ├── viz_retrieval_gallery.png
│   ├── viz_tsne.png
│   └── viz_failure_analysis.png
└── preprocessed/                  # Cached bg-removed images
```

---

## Running on Google Colab

1. Zip your image folder and upload to Google Drive at `My Drive/fashion-week-data.zip`
2. Open `src/fashion_retrieval.ipynb` in Colab
3. Set runtime to **GPU** (Runtime → Change runtime type → T4)
4. Run Cell 1 — installs packages and prints "RESTART REQUIRED"
5. Click **Runtime → Restart session**, then **Runtime → Run all**
6. Outputs are saved back to your Drive automatically

---

## Dependencies

```
torch · transformers · faiss-cpu · rembg[cpu] · scikit-learn · numpy>=2.0 · pillow · tqdm
```
