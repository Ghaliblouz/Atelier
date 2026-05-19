# ATELIER — Fashion Recommender System

A Netflix/Spotify-style fashion recommender system built for a Recommender Systems course (45% of final grade).

---

## Architecture

```
STREAMLIT APP (3 pages)
  │
  ├── Home (Netflix feed)      → ALS "For You" + TF-IDF "Trending" + ALS item-item
  ├── Item Detail              → TF-IDF similar items + cross-category "Complete the Look"
  └── AI Stylist (chatbot)     → FAISS + Groq LLaMA 3.1  [BONUS +4 pts]
           │
           ▼
     src/pipeline.py  (AtelierPipeline — @st.cache_resource singleton)
           │
     ┌─────┼──────────────────────────┐
     ▼     ▼           ▼              ▼
  TF-IDF  ALS       BPR/NCF       FAISS+LLM
  Annoy   implicit  implicit/     LangChain
                    PyTorch       Groq
```

---

## Dataset

**Fashion Product Images Dataset** (Kaggle) — `data/styles.csv`

| Column | Description |
|---|---|
| id | Unique item ID |
| gender | Men / Women |
| masterCategory | Apparel, Footwear, Accessories |
| articleType | Tshirts, Jeans, Casual Shoes, … |
| baseColour | Color name |
| season | Summer / Winter / Spring / Fall |
| usage | Casual, Formal, Sports, Ethnic, Party |
| productDisplayName | Product name |

44,424 items — pure item catalog (no user interaction data).

---

## Models

| Algorithm | Notebook | Metric |
|---|---|---|
| TF-IDF + Annoy (content-based) | `01_content_based_tfidf.ipynb` | nDCG@10 |
| ALS (collaborative filtering) | `02_als_simulated.ipynb` | Style P@10 |
| BPR (collaborative filtering) | `03_bpr_simulated.ipynb` | Style P@10 |
| NCF GMF+MLP (neural CF) | `04_ncf_pytorch.ipynb` | HR@10 / nDCG@10 |
| FAISS + LLaMA 3.1 (bonus) | — | Live demo |

**Simulated users**: 87 virtual user profiles (gender × usage × season) act as the "user IDs" for collaborative filtering models.

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Download **Fashion Product Images Dataset** from Kaggle and place `styles.csv` in the `data/` folder:

```
data/styles.csv
```

### 3. Configure API keys

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
SERPAPI_KEY=your_serpapi_key_here
```

- **GROQ_API_KEY** — required for the AI Stylist chatbot ([console.groq.com](https://console.groq.com))
- **SERPAPI_KEY** — required for product image fetching ([serpapi.com](https://serpapi.com)); images are cached to `models/image_cache.json` after first fetch

### 4. Generate model artifacts

Run the notebooks **in order** from the `data/` folder:

```bash
data/01_content_based_tfidf.ipynb   → models/tfidf_vectorizer.pkl + tfidf_annoy.ann
data/02_als_simulated.ipynb         → models/als_model.pkl + als_encoders.pkl
data/03_bpr_simulated.ipynb         → models/bpr_model.pkl + bpr_encoders.pkl
data/04_ncf_pytorch.ipynb           → models/ncf_model.pt  + ncf_encoders.pkl
```

The FAISS index (`models/faiss_index/`) is built automatically on first run of the AI Stylist page.

---

## Run the App

```bash
streamlit run app/main.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## File Structure

```
Recommender_system_project/
├── .env                            ← API keys (not in git)
├── .gitignore
├── README.md
├── requirements.txt
├── LICENSE
│
├── data/
│   ├── styles.csv                  ← download from Kaggle (not in git)
│   ├── 00_eda.ipynb
│   ├── 01_content_based_tfidf.ipynb
│   ├── 02_als_simulated.ipynb
│   ├── 03_bpr_simulated.ipynb
│   └── 04_ncf_pytorch.ipynb
│
├── models/                         ← generated artifacts (not in git)
│   ├── tfidf_vectorizer.pkl
│   ├── tfidf_annoy.ann             ← ~1.3 GB
│   ├── items_clean.parquet
│   ├── als_model.pkl + als_encoders.pkl
│   ├── bpr_model.pkl + bpr_encoders.pkl
│   ├── ncf_model.pt  + ncf_encoders.pkl
│   ├── image_cache.json            ← SerpApi results cache (auto-built)
│   └── faiss_index/                ← auto-built on first AI Stylist run
│
├── src/
│   ├── preprocessing.py            ← shared data loading + feature engineering
│   ├── pipeline.py                 ← AtelierPipeline orchestrator
│   ├── llm.py                      ← Groq + SerpApi helpers
│   ├── utils.py                    ← stateless helpers (state parsing, scoring)
│   └── retrieval/
│       ├── tfidf_retriever.py
│       ├── als_retriever.py
│       ├── bpr_retriever.py
│       ├── ncf_retriever.py
│       └── faiss_retriever.py
│
└── app/
    ├── main.py                     ← Streamlit entrypoint (landing page)
    ├── pages/
    │   ├── 1_Home.py               ← Netflix-style discovery feed
    │   ├── 2_Item_Detail.py        ← Similar items + complete the look
    │   └── 3_AI_Stylist.py         ← Chatbot (bonus)
    └── components/
        ├── item_card.py            ← reusable card renderer
        ├── image_cache.py          ← SerpApi fetch + persistent disk cache
        └── profile_sidebar.py      ← gender / occasion / season selector
```

---

## License

MIT — see [LICENSE](LICENSE).
