"""
Dataset Inspection and Exploratory Analysis

Explores a PubMed-style biomedical abstracts collection, summarizes publication metadata, and identifies frequent terms in paper titles.

Run from the repository root after placing the required data files in data/raw/.
"""


# Dataset Inspection and Exploratory Analysis

# Importing some Libraries
from collections import namedtuple, defaultdict, Counter
import pickle, bz2


# Loading the Dataset
from pathlib import Path

DATA_DIR = Path("data/raw")

Summaries_file = DATA_DIR / "emotion_Summaries.pkl.bz2"
Summaries = pickle.load( bz2.BZ2File( Summaries_file, 'rb' ) )

paper = namedtuple( 'paper', ['title', 'authors', 'year', 'doi'] )

for (id, paper_info) in Summaries.items():
    Summaries[id] = paper( *paper_info )

Summaries[34630934]

Summaries[34630934].title


# Dataset Statistics
import matplotlib.pyplot as plt

# show plots inline within the notebook

# set plots' resolution
plt.rcParams['savefig.dpi'] = 100


# Papers per Year
paper_years = [ p.year for p in Summaries.values() ]
papers_per_year = sorted( Counter(paper_years).items() )

print('Number of papers in the dataset per year for the past decade:')
print(papers_per_year[-10:])

papers_per_year_since_1940 = [ (y,count) for (y,count) in papers_per_year if y >= 1940 ]
years_since_1940 = [ y for (y,count) in papers_per_year_since_1940 ]
nr_papers_since_1940 = [ count for (y,count) in papers_per_year_since_1940 ]

print('Number of papers in the dataset published since 1940:')
print(sum(nr_papers_since_1940))

plt.bar(x=years_since_1940, height=nr_papers_since_1940, width=1.0)
plt.xlim(1940, 2021)
plt.xlabel('year')
plt.ylabel('nr. of papers');

plt.hist( x=[p.year for p in Summaries.values()], bins=range(1940,2023) );
plt.xlim(1940, 2022)
plt.xlabel('year')
plt.ylabel('number of papers');


# Papers per Author
# flattening the list of lists of authors:
flat_author_list = [ auth for paper in Summaries.values() for auth in paper.authors ]

nr_papers_by_author = Counter( flat_author_list )

print('Number of authors in the dataset with distinct names:')
print(len(nr_papers_by_author))

print('Top 50 authors with greatest number of papers:')
print(sorted(nr_papers_by_author.items(), key=lambda i:i[1], reverse=True)[:50])

plt.hist( x=list(nr_papers_by_author.values()), bins=range(101), log=True )
plt.xlabel('number of papers authored')
plt.ylabel('number of authors');


# Authors per Paper
plt.hist(x=[ len(p.authors) for p in Summaries.values() ], bins=range(20), align='left', density=True)
plt.xlabel('number of authors in one paper')
plt.ylabel('fraction of papers')
plt.xlim(-0.5, 15.5);


# Words in Titles
words = [ word.lower() for paper in Summaries.values() for word in paper.title.split(' ') ]
word_counts = Counter(words)

print('Number of distinct words in the paper titles:')
print(len(word_counts))


# Yearly publication trend
first_authors_at_year = {}
for paper in Summaries.values():
    year = paper.year
    if paper.authors:
        first_author = paper.authors[0]
    first_authors_at_year[year] = first_author
first_authors_1965 = first_authors_at_year[1965]
print(f"{first_authors_1965}")


# Author productivity over time
years = range(1965, 2022)
author_counts = []
for year in years:
    unique_authors = first_authors_at_year[year]
    author_counts.append(len(unique_authors))

plt.bar(years, author_counts)
plt.xlabel('Year')
plt.ylabel('Number of Authors')


# Most frequent title terms
filtered_words = [word for word in word_counts if len(word) >= 4]
top_words = word_counts.most_common(19)
for word, frequency in top_words:
    if word in filtered_words:
        print(f"{word}: {frequency}")


# Frequency curve for common title terms
sorted_words = word_counts.most_common(100)
word_frequencies = [freq for word, freq in sorted_words]
x_values = range(1, 101)

plt.plot(x_values, word_frequencies)
plt.ylabel('Frequency')
plt.xlabel('Top 100 Words')


# Observations from exploratory analysis
