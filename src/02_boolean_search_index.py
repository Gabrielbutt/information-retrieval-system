"""
Boolean Search Index

Builds an inverted index over paper titles and abstracts, then implements Boolean AND/OR retrieval over sorted posting lists.

Run from the repository root after placing the required data files in data/raw/.
"""


# Boolean Search Index

# Loading the Data
from pathlib import Path

DATA_DIR = Path("data/raw")

Summaries_file = DATA_DIR / "emotion_Summaries.pkl.bz2"
Abstracts_file = DATA_DIR / "emotion_Abstracts.pkl.bz2"

import pickle, bz2
from collections import namedtuple

Summaries = pickle.load( bz2.BZ2File( Summaries_file, 'rb' ) )

paper = namedtuple( 'paper', ['title', 'authors', 'year', 'doi'] )

for (id, paper_info) in Summaries.items():
    Summaries[id] = paper( *paper_info )
    
Abstracts = pickle.load( bz2.BZ2File( Abstracts_file, 'rb' ) )

Summaries[34644547]

Abstracts[34644547]


# Some Utility Functions
def tokenize(text):
    """
    Function that tokenizes a string in a rather naive way. Can be extended later.
    """
    return text.split(' ')

def preprocess(tokens):
    """
    Perform linguistic preprocessing on a list of tokens. Can be extended later.
    """
    result = []
    for token in tokens:
        result.append(token.lower())
    return result

print(preprocess(tokenize("Emotionally expressive music and dance occur together across the world.")))

from IPython.display import display, HTML
import re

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

display_summary(34644547, show_abstract=True)


# Creating our first index
from collections import defaultdict

inverted_index = defaultdict(list)

# This can take a few seconds:
for id in sorted(Summaries.keys()):
    term_set = set(preprocess(tokenize(Summaries[id].title)))
    if id in Abstracts:
        term_set.update(preprocess(tokenize(Abstracts[id])))
    for term in term_set:
        inverted_index[term].append(id)

print(inverted_index['music'])

query_word = 'dance'
for i in inverted_index[query_word]:
    display_summary(i, show_abstract=True)


# AND merge for posting lists
def merge_and(sorted_list1, sorted_list2):
    merged_result = []
    i, j = 0, 0  

    while i < len(sorted_list1) and j < len(sorted_list2):
        if sorted_list1[i] == sorted_list2[j]:
            merged_result.append(sorted_list1[i])
            i += 1
            j += 1
        elif sorted_list1[i] < sorted_list2[j]:
            i += 1
        else:
            j += 1

    return merged_result

print(merge_and([3, 5, 8, 10], [5, 7, 8, 12]))


# OR merge for posting lists
def merge_or(sorted_list1, sorted_list2):
    merged_result = []
    i, j = 0, 0  

    while i < len(sorted_list1) and j < len(sorted_list2):
        if sorted_list1[i] < sorted_list2[j]:
            merged_result.append(sorted_list1[i])
            i += 1
        elif sorted_list1[i] > sorted_list2[j]:
            merged_result.append(sorted_list2[j])
            j += 1
        else:
            merged_result.append(sorted_list1[i])
            i += 1
            j += 1

    while i < len(sorted_list1):
        merged_result.append(sorted_list1[i])
        i += 1

    while j < len(sorted_list2):
        merged_result.append(sorted_list2[j])
        j += 1

    return merged_result

print(merge_or([3, 5, 8, 10], [5, 7, 8, 12]))


# Boolean AND retrieval
def query_and(query, inverted_index):
    query_terms = preprocess(tokenize(query))
    
    final_result = None  
    
    for word in query_terms:
        if word in inverted_index:
            if final_result is None:
                final_result = inverted_index[word]
            else:
                final_result = merge_and(final_result, inverted_index[word])
        else:
            return [] 
    
    if final_result is not None:
        return final_result
    else:
        return [] 
    
query = "low music"
result = query_and(query, inverted_index)
print(result)


# Boolean OR retrieval
def query_or(query, inverted_index):
    query_terms = preprocess(tokenize(query))
    
    final_result = []
    
    for word in query_terms:
        if word in inverted_index:
            final_result = merge_or(final_result, inverted_index[word])
    
    return final_result

query = "spanish french"
result = query_or(query, inverted_index)
print(result)


# Limitations of naive tokenization
