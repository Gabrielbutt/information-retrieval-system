"""
Topic Modeling and Document Clustering

Uses LDA topic models to project documents into a topic landscape and visualize biomedical research themes.

Run from the repository root after placing the required data files in data/raw/.
"""


# Topic Modeling and Document Clustering

# Shared retrieval utilities
import pickle, bz2
from collections import defaultdict, namedtuple, Counter
from math import log10, sqrt
from IPython.display import display, HTML
import matplotlib.pyplot as plt

# show plots inline within the notebook

# set plots' resolution
plt.rcParams['savefig.dpi'] = 100

from pathlib import Path

DATA_DIR = Path("data/raw")

Ids_file = DATA_DIR / "emotion_Ids.pkl.bz2"
Summaries_file = DATA_DIR / "emotion_Summaries.pkl.bz2"
Abstracts_file = DATA_DIR / "emotion_Abstracts.pkl.bz2"

Ids = pickle.load( bz2.BZ2File( Ids_file, 'rb' ) )
Summaries = pickle.load( bz2.BZ2File( Summaries_file, 'rb' ) )
Abstracts = pickle.load( bz2.BZ2File( Abstracts_file, 'rb' ) )

paper = namedtuple( 'paper', ['title', 'authors', 'year', 'doi'] )

for (id, paper_info) in Summaries.items():
    Summaries[id] = paper( *paper_info )

def display_summary( id, show_abstract=False, show_id=True, extra_text='' ):
    """
    Function for printing a paper's summary through IPython's Rich Display System.
    Trims long author lists, and adds a link to the paper's DOI (when available).
    """
    s = Summaries[id]
    lines = []
    title = s.title
    if s.doi != '':
        title = '<a href=http://dx.doi.org/{:s}>{:s}</a>'.format(s.doi, title)
    title = '<strong>' + title + '</strong>'
    lines.append(title)
    authors = ', '.join( s.authors[:20] ) + ('' if len(s.authors) <= 20 else ', ...')
    lines.append(str(s.year) + '. ' + authors)
    if (show_abstract):
        lines.append('<small><strong>Abstract:</strong> <em>{:s}</em></small>'.format(Abstracts[id]))
    if (show_id):
        lines.append('[ID: {:d}]'.format(id))
    if (extra_text != ''):
         lines.append(extra_text)
    display( HTML('<br>'.join(lines)) )

chars = set('abcdefghijklmnopqrstuvwxyz ')

def tokenize(text):
    return ''.join(filter(chars.__contains__, text)).split(' ')

def preprocess(tokens):
    result = []
    for token in tokens:
        result.append(token.lower())
    return result

inverted_index = defaultdict(list)

for id in sorted(Summaries.keys()):
    term_set = set(preprocess(tokenize(Summaries[id].title)))
    if id in Abstracts:
        term_set.update(preprocess(tokenize(Abstracts[id])))
    for term in term_set:
        inverted_index[term].append(id)


# Data preparation
doc_list = [id for (id, abstract) in Abstracts.items()]

print(len(doc_list))

short_term_list = [
    t for t in list(inverted_index.keys())
    if (len(inverted_index[t]) > 100 and len(inverted_index[t]) < 0.1*len(doc_list))
]

print(len(short_term_list))

import numpy as np

doc_term_matrix = np.zeros((len(doc_list), len(short_term_list)), np.bool_)

# Make a temporary dictionary object for fast lookup:
short_term_map = {}
for i in range(len(short_term_list)):
    short_term_map[short_term_list[i]] = i

for d in range(0,len(doc_list)):
    for token in preprocess(tokenize(Abstracts[doc_list[d]])):
        if (token in short_term_map):
            doc_term_matrix[d,short_term_map[token]] = True

termid = short_term_list.index('future')
print(termid)

docid = doc_list.index(34646178)
print(docid)

doc_term_matrix[docid,termid]


# Topic Modeling
import lda

model10 = lda.LDA(n_topics=10, n_iter=50, random_state=1)

model10.fit(doc_term_matrix);

def show_topics(m):
    for i, topic_dist in enumerate(m.topic_word_):
        topic_words = np.array(short_term_list)[np.argsort(topic_dist)][:-9:-1]
        print('Topic {}: {}'.format(i, ' '.join(topic_words)))

show_topics(model10)

doc_topic10 = model10.doc_topic_
doc_topic10[100,:]

np.argmax(doc_topic10[100,:])

sum(doc_topic10[100,:])

# Make the plots a bit larger:
plt.rcParams["figure.figsize"] = [10, 10]

plt.scatter(doc_topic10[:,0], doc_topic10[:,1], marker='.', alpha=0.3);

s = len(doc_topic10[:,0])
red_n = int(s/2)
green_n = s - red_n
color_list = ['r'] * red_n + ['g'] * green_n

plt.scatter(doc_topic10[:,0], doc_topic10[:,1], marker='.', alpha=0.3, color=color_list);

plt.scatter(doc_topic10[:,0], doc_topic10[:,1], marker='.', alpha=0.3)

i = doc_list.index(34646178)
plt.scatter(doc_topic10[i,0], doc_topic10[i,1], s=500, marker='o', color='k');


# Three-topic LDA model
model3 = lda.LDA(n_topics=3, n_iter=50, random_state=1)
model3.fit(doc_term_matrix)

# Call show_topics
show_topics(model3)


# Two-dimensional topic landscape
three_topic = model3.doc_topic_

plt.scatter(topic3[:, 0], three_topic[:, 1], marker='.', alpha=0.3)

plt.xlabel('Topic 0')
plt.ylabel('Topic 1')


# Topic labels from a richer model
def show_top_papers_on_topic(topic):

    top_papers = np.argsort(doc_topic10[:, topic])[::-1][:3]

    for index in top_papers:
        display_summary(doc_list[index], show_abstract=True)
        
show_top_papers_on_topic(0)

topic_labels = [
    'Emotion suppression',
    'Parenting',
    'pain perception',
    'Mental Health',
    'Emotion Processing',
    'Antisocial behaviors',
    'Mental Health Studies',
    'Neuroimaging',
    'Emotion Recognition',
    'emotional information for future adaptive behavior' 
]


# Cluster-colored topic visualization
import matplotlib.patches as mpatches
import matplotlib.cm as cm

colors = cm.rainbow(np.linspace(0, 1, 10))

clusters = [np.argmax(doc_topic10[i, :]) for i in range(len(doc_list))]

colours = [colors[cluster] for cluster in clusters]

plt.scatter(doc_topic3[:, 0], doc_topic3[:, 1], c=colours)

plt.xlabel('Topic 0')
plt.ylabel('Topic 1')

plt.legend(handles=[mpatches.Patch(color=colors[i], label=topic_labels[i]) for i in range(0,10)]);


# Paper lookup within topic space
def show_paper(doc_id):
    documentindex = doc_list.index(doc_id)
    documentposition = doc_topic3[documentindex, :]
    colours = [colors[cluster] for cluster in clusters]
    
    plt.scatter(doc_topic3[:, 0], doc_topic3[:, 1], c=colours)
    plt.scatter(documentposition[0], documentposition[1], c='black', s=200, edgecolors='black')
    plt.xlabel('Topic 0')
    plt.ylabel('Topic 1')
    plt.legend(handles=[mpatches.Patch(color=colors[i], label=topic_labels[i]) for i in range(10)])


# Demonstrate the function for paper 23145260
show_paper(23145260)
