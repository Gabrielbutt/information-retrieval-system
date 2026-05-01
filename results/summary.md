# Results Summary

This repository demonstrates a complete information retrieval workflow over biomedical article metadata and abstracts.

## Exploratory analysis

- Publication trends are explored by year.
- Author productivity is summarized using metadata from the paper summaries.
- Frequent title terms are extracted and plotted as a frequency curve.
- Example high-frequency terms include `emotion`, `emotional`, `social`, `regulation`, and `facial`.

## Boolean retrieval

- An inverted index is built from titles and abstracts.
- Sorted posting-list merge functions support Boolean AND and OR search.
- The implementation highlights the limitations of naive whitespace tokenization.

## Ranked retrieval

- Tokenization is improved using NLTK stemming.
- TF-IDF scoring is added for ranked results.
- Two retrieval variants are demonstrated:
  - `ntn.nnn`
  - `ntc.ntc` with cosine-style normalization

## Search evaluation

- Two academic search engines are compared using relevance assessments.
- Cohen's kappa results from the notebook:
  - Google Scholar: `0.0476`
  - Semantic Scholar: `0.5833`
- Precision@10 results:
  - Google Scholar assessor 1: `0.70`
  - Google Scholar assessor 2: `0.70`
  - Semantic Scholar assessor 1: `0.60`
  - Semantic Scholar assessor 2: `0.60`

## Link analysis

- Citation and co-authorship networks are constructed.
- PageRank is computed on the citation graph.
- The notebook reports:
  - Citation graph nodes: `213,152`
  - Citation graph edges: `562,891`
  - Minimum PageRank paper ID: `28402574`
  - Maximum PageRank paper ID: `12382205`
- TF-IDF search scores are combined with PageRank to demonstrate link-aware retrieval.

## Topic modeling and clustering

- LDA is used to model latent themes in the abstract collection.
- A 3-topic model creates a 2D topic landscape.
- A 10-topic model is used to assign cluster colors and labels.
- Example discovered topic themes include mental health, parenting, emotion processing, neuroimaging, and emotion recognition.

Visualizations are stored as notebook outputs. Re-run the notebooks after adding the dataset to regenerate the figures.
