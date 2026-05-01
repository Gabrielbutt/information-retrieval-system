"""
Ranked Retrieval with TF-IDF

Improves tokenization with stemming and adds TF-IDF scoring to return ranked document results.

Run from the repository root after placing the required data files in data/raw/.
"""


# Ranked Retrieval with TF-IDF

# Loading the Data and Defining Auxiliary Functions
from pathlib import Path

DATA_DIR = Path("data/raw")

import pickle, bz2, re
from collections import namedtuple, defaultdict, Counter
from IPython.display import display, HTML
from math import log10, sqrt

Summaries_file = DATA_DIR / "emotion_Summaries.pkl.bz2"
Abstracts_file = DATA_DIR / "emotion_Abstracts.pkl.bz2"

Summaries = pickle.load( bz2.BZ2File( Summaries_file, 'rb' ) )
Abstracts = pickle.load( bz2.BZ2File( Abstracts_file, 'rb' ) )

paper = namedtuple( 'paper', ['title', 'authors', 'year', 'doi'] )
for (id, paper_info) in Summaries.items():
    Summaries[id] = paper( *paper_info )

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

inverted_index = defaultdict(list)

for id in sorted(Summaries.keys()):
    term_set = set(preprocess(tokenize(Summaries[id].title)))
    if id in Abstracts:
        term_set.update(preprocess(tokenize(Abstracts[id])))
    for term in term_set:
        inverted_index[term].append(id)


# Stemming
from nltk.tokenize import word_tokenize
from nltk.stem.snowball import EnglishStemmer
import nltk
nltk.download('punkt', quiet=True)
stemmer = EnglishStemmer()

s = '''Good muffins cost $3.88\nin New York.  Please buy me two of them.\n\nThanks.'''

print('INPUT TEXT:\n ', s)

print('TOKENIZE: ', tokenize(s))
print('WORD TOKENIZE: ', word_tokenize(s))

print(stemmer.stem("processes"))


# Ranking
tf_matrix = defaultdict(Counter)

for doc_id in Summaries.keys():
    tokens = preprocess(tokenize(Summaries[doc_id].title))
    if (doc_id in Abstracts):
        tokens.extend(preprocess(tokenize(Abstracts[doc_id])))
    tf_matrix[doc_id] = Counter(tokens)

def tf(t,d):
    return float(tf_matrix[d][t])

def df(t):
    return float(len(inverted_index[t]))

num_documents = float(len(Summaries))

print(tf('music', 33269144))
print(df('music'))
print(num_documents)


# Smarter tokenization and stemming
# Smarter linguistic processing

def smart_tokenize_and_preprocess(text):
    """
    Tokenize and preprocess the given text using NLTK's functions for tokenization and stemming.
    """
    stemmer = EnglishStemmer()
    
    token = word_tokenize(text)

    token = [word.lower() for word in token if word.isalpha()]

    token = [stemmer.stem(word) for word in token]

    return token

# To test it:
print(smart_tokenize_and_preprocess("Books about Information Retrieval (IR) etc. cost at least $25.00!"))

# Below, we create our smarter index (based on a subset of the documents for demonstration purposes)
smarter_index = defaultdict(list)

# Here we define the subset (somewhat arbitrary):
subset_of_ids = list(key for key in Summaries.keys() if 33000000 <= key < 34000000)

# Building our smarter index:
for id in sorted(subset_of_ids):
    term_set = set(smart_tokenize_and_preprocess(Summaries[id].title))
    if id in Abstracts:
        term_set.update(smart_tokenize_and_preprocess(Abstracts[id]))
    for term in term_set:
        smarter_index[term].append(id)

# Smarter and_query based on the smarter tokenize and preprocess functions

def and_merge(sorted_list1, sorted_list2):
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

def and_query(query, inverted_index):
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

def smarter_and_query(query_string):
    query_terms = smart_tokenize_and_preprocess(query_string)

    and_list = smarter_index.get(query_terms[0], [])

    for term in query_terms[1:]:
        term_ids = smarter_index.get(term, [])
        and_list = and_merge(and_list, term_ids)

    return and_list


# Testing improved retrieval behavior
smarter_and_query("dance music Billboard")


# TF-IDF weighting
def idf(t):
    return log10((num_documents + 1) / (df(t) + 1))

def tfidf(t, d):
    return tf(t, d) * idf(t)

print(tfidf('children', 33269144))
print(tfidf('music', 33269144))
print(tfidf('role', 33269144))


# Ranked retrieval using ntn.nnn
from math import log10
def or_merge(sorted_list1, sorted_list2):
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

def or_query(query_terms, inverted_index):
    final_result = []

    for word in query_terms:
        if word in inverted_index:
            final_result = or_merge(final_result, inverted_index[word])

    return final_result


def score_ntn_nnn(query_terms, document_id):
    score = 0

    for term in query_terms:
        score += tfidf(term, document_id)

    return score

def query_ntn_nnn(query_string):
    query = preprocess(tokenize(query_string))

    c_documents = or_query(query, inverted_index)

    r_documents = [(doc_id, score_ntn_nnn(query, doc_id)) for doc_id in c_documents]
    r_documents.sort(key=lambda x: x[1], reverse=True)

    for doc_id, score in r_documents[:10]:
        display_summary(doc_id, extra_text=f'Score: {score}')

# Example query:
query_ntn_nnn("effect of music and dance for young adults")


# Cosine-normalized retrieval using ntc.ntc
tfidf_length_values = defaultdict(int)

for doc_id in Summaries.keys():
    l = 0
    for t in tf_matrix[doc_id].keys():
        l += tfidf(t,doc_id) ** 2
    tfidf_length_values[doc_id] = sqrt(l)

def tfidf_length(d):
    return tfidf_length_values[d]

def score_ntc_ntc(query, doc_id):
    score = 0
    for term in query:
        if term in tf_matrix[doc_id]:
            score += tfidf(term, doc_id) * tfidf(term, doc_id)  
    if tfidf_length(doc_id) != 0:
        score /= tfidf_length(doc_id)
    return score

def query_ntc_ntc(query_string):
    query_terms = preprocess(tokenize(query_string))
    scores = defaultdict(int)

    for doc_id in Summaries.keys():
        scores[doc_id] = score_ntc_ntc(query_terms, doc_id)

    sorted_docs = sorted(scores.items(), key=lambda item: item[1], reverse=True)

    for doc_id, score in sorted_docs[:10]:
        if score > 0:
            display_summary(doc_id, extra_text=f'Score: {score:.4f}')

# Example query:
query_ntc_ntc("effect of music and dance for young adults")
