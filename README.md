# Biomedical Information Retrieval Toolkit

A portfolio-style information retrieval project that explores how search engines can be built, improved, evaluated, and analyzed over a biomedical abstracts collection.

The project starts with dataset inspection, builds a Boolean inverted index, improves retrieval using stemming and TF-IDF, evaluates search quality with relevance metrics, adds graph-based PageRank signals, and finishes with topic modeling and clustering.

## Main features

- Exploratory analysis of biomedical paper metadata
- Inverted index construction for title and abstract search
- Boolean AND/OR retrieval using sorted posting-list merging
- Smarter tokenization with stemming
- TF-IDF ranked retrieval
- Search evaluation using Cohen's kappa and Precision@10
- Co-authorship and citation network analysis
- PageRank-enhanced document ranking
- LDA topic modeling and topic-space visualization

## Repository structure

```text
.
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_boolean_search_index.ipynb
│   ├── 03_ranked_retrieval_tfidf.ipynb
│   ├── 04_search_engine_evaluation.ipynb
│   ├── 05_link_analysis_pagerank.ipynb
│   └── 06_topic_modeling_clustering.ipynb
├── src/
│   ├── 01_dataset_inspection.py
│   ├── 02_boolean_search_index.py
│   ├── 03_ranked_retrieval_tfidf.py
│   ├── 04_search_engine_evaluation.py
│   ├── 05_link_analysis_pagerank.py
│   └── 06_topic_modeling_clustering.py
├── data/
│   └── raw/
│       └── README.md
├── results/
│   └── summary.md
├── requirements.txt
└── .gitignore
```

## Technologies used

- Python
- Jupyter Notebook
- NumPy
- Matplotlib
- Scikit-learn
- NLTK
- NetworkX
- lda

## Dataset

The project expects a PubMed-style dataset stored as compressed pickle files.

Place these files in `data/raw/`:

```text
emotion_Summaries.pkl.bz2
emotion_Abstracts.pkl.bz2
emotion_Ids.pkl.bz2
emotion_Citations.pkl.bz2
```

The dataset files are not included in the repository because they may be large and source-specific. The notebooks use relative paths so the project can run from a cloned GitHub repo.

## Installation

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

On Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to run

Start Jupyter:

```bash
jupyter notebook
```

Then open the notebooks in order:

1. `notebooks/01_dataset_inspection.ipynb`
2. `notebooks/02_boolean_search_index.ipynb`
3. `notebooks/03_ranked_retrieval_tfidf.ipynb`
4. `notebooks/04_search_engine_evaluation.ipynb`
5. `notebooks/05_link_analysis_pagerank.ipynb`
6. `notebooks/06_topic_modeling_clustering.ipynb`

The notebooks are designed as a progression, but each one contains the setup needed for its own analysis.

## Results

Key outputs are summarized in `results/summary.md`.

Highlights include:

- Boolean retrieval over an inverted index
- TF-IDF ranked search results
- Cohen's kappa and Precision@10 evaluation
- PageRank scores over a citation network
- Topic modeling visualizations and document clustering

## What I learned

This project helped me connect classic information retrieval concepts with practical implementation details:

- How inverted indexes make search efficient
- Why tokenization and preprocessing strongly affect retrieval quality
- How TF-IDF changes search from exact matching to ranked retrieval
- How relevance judgments can be evaluated quantitatively
- How graph structure can improve search ranking
- How topic modeling can reveal structure in a large text collection

## Future improvements

- Add a small sample dataset for demo runs
- Wrap retrieval functions into a reusable Python package
- Add unit tests for posting-list merges and scoring functions
- Build a small Streamlit search interface
- Compare TF-IDF ranking against BM25
- Add modern embedding-based semantic search
