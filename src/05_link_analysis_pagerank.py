"""
Link Analysis and PageRank Search

Builds author and citation networks, computes PageRank scores, and blends link-based importance with ranked retrieval.

Run from the repository root after placing the required data files in data/raw/.
"""


# Link Analysis and PageRank Search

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
Citations_file = DATA_DIR / "emotion_Citations.pkl.bz2"
Abstracts_file = DATA_DIR / "emotion_Abstracts.pkl.bz2"

Ids = pickle.load( bz2.BZ2File( Ids_file, 'rb' ) )
Summaries = pickle.load( bz2.BZ2File( Summaries_file, 'rb' ) )
Citations = pickle.load( bz2.BZ2File( Citations_file, 'rb' ) )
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

def tokenize(text):
    return text.split(' ')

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

def idf(t):
    return log10((num_documents + 1)/(df(t) + 1))

def tfidf(t,d):
    return tf(t,d) * idf(t)


# Co-authorship network
papers_of_author = defaultdict(set)

for (id, p) in Summaries.items():
    for a in p.authors:
        papers_of_author[a].add(id)

papers_of_author['Eriksen HR']

for id in papers_of_author['Eriksen HR']:
    display_summary(id)

coauthors = defaultdict(set)

for p in Summaries.values():
    for a in p.authors:
        coauthors[a].update(p.authors)

# The code above results in each author being listed as having co-authored with himself/herself.
# We remove these self-references here:
for (a, ca) in coauthors.items():
    ca.remove(a)

print(', '.join( coauthors['Eriksen HR'] ))

print(', '.join( coauthors['Suedfeld P'] ))

print('Number of nodes (authors): ', len(coauthors))

# We divide by two here to account for the fact that each edge is represented twice (see above):
coauthor_rel_count = int(sum( len(c) for c in coauthors.values() ) / 2)
print('Number of links (co-authorship relations): ', coauthor_rel_count)

plt.hist( x=[ len(ca) for ca in coauthors.values() ], bins=range(60) )
plt.xlabel('number of co-authors')
plt.ylabel('number of researchers')
plt.xlim(0,51);


# Citations network
papers_citing = Citations  # no changes needed, this is what we are storing already in the Citations dataset

cited_by = defaultdict(list)

for ref, papers_citing_ref in papers_citing.items():
    for id in papers_citing_ref:
        cited_by[ id ].append( ref )

paper_id = 26784347
refs = { id : Summaries[id].title for id in cited_by[paper_id] }
print(len(refs), 'references found for paper', paper_id)
refs

{ id : Summaries.get(id,['??'])[0]  for id in papers_citing[paper_id] }

paper_id2 = 34138924
refs2 = { id : Summaries[id].title for id in cited_by[paper_id2] }
print(len(refs2), 'references identified for the paper with id', paper_id2)
refs2

n = len(Ids)
print('Number of papers in our subset: {:d} ({:.2f} %)'.format(n, 100.0) )

with_citation = [ id for id in Ids if papers_citing[id] != [] ]
with_citation_rel = 100. * len(with_citation) / n
print('Number of papers cited at least once: {:d} ({:.2f} %)'.format(len(with_citation), with_citation_rel) )

isolated = set( id for id in Ids if papers_citing[id] == [] and id not in cited_by )
isolated_rel = 100. * len(isolated) / n
print('Number of isolated nodes:  {:d} ({:.2f} %)'.format(len(isolated), isolated_rel) )

id_set = set( Ids )
citing_set = set( cited_by.keys() )

outsiders = citing_set - id_set   # set difference
nodes = citing_set | id_set   # set union
non_isolated = nodes - isolated   # set difference

print('Overall number of nodes: {:d} ({:.2f} %)'.format(len(nodes), 100.0) )

non_isolated_rel = 100. * len(non_isolated) / len(nodes)
print('Number of non-isolated nodes: {:d} ({:.2f} %)'.format(len(non_isolated), non_isolated_rel) )

outsiders_rel = 100. * len(outsiders) / len(nodes)
print('Number of nodes outside our subset: {:d} ({:.2f} %)'.format( len(outsiders), outsiders_rel ) )

all_citations = [ c for citing in papers_citing.values() for c in citing ]
outsider_citations = [ c for citing in papers_citing.values() for c in citing if c in outsiders ]

print('Overall number of links (citations): {:d} ({:.2f} %)'.format(len(all_citations), 100.0) )

outsider_citations_rel = 100. * len(outsider_citations) / len(all_citations)
print('Citations outside the subset: {:d} ({:.2f} %)'.format(len(outsider_citations), outsider_citations_rel) )

citation_count_per_paper = [ (id, len(citations)) for (id,citations) in papers_citing.items() ]
sorted_by_citation_count = sorted(citation_count_per_paper, key=lambda i:i[1], reverse=True)

for (id, c) in sorted_by_citation_count[:10]:
    display_summary(id, extra_text = 'Citation count: ' + str(c))


# Link Analysis for Search Engines
import networkx as nx

G = nx.DiGraph(cited_by)

#print(nx.info(G)) //outdated function
print('Number of nodes:', G.number_of_nodes())
print('Number of edges:', G.number_of_edges())
print('Directed graph:', nx.is_directed(G))
print('Density of graph:', nx.density(G))

G.add_nodes_from(isolated)

#print(nx.info(G)) //outdated function
print('Number of nodes:', G.number_of_nodes())
print('Number of edges:', G.number_of_edges())
print('Directed graph:', nx.is_directed(G))
print('Density of graph:', nx.density(G))


# Citation in-degree distribution
in_degrees = dict(G.in_degree())

plt.hist(list(in_degrees.values()), bins=range(1, 51))
plt.title('The distribution of the number of incoming links')
plt.xlabel('In-Degree')
plt.ylabel('Number of Papers')


# PageRank calculation
pageranks = nx.pagerank(G)

papers_cited = [paper_id for paper_id, citations in papers_citing.items() if len(citations) == 10]

sortedp = sorted(papers_cited, key=lambda x: pageranks[x])

min_pagerank = sortedp[0]
max_pagerank = sortedp[-1]


print("Minimum PageRank:")
print("Paper ID:", min_pagerank)
print("PageRank Value: {:.6f}".format(pageranks[min_pagerank]))

print("\nMaximum PageRank:")
print("Paper ID:", max_pagerank)
print("PageRank Value: {:.6f}".format(pageranks[max_pagerank]))


# PageRank diagnostics
min_pagerank_c = len(papers_citing[min_pagerank])
max_pagerank_c = len(papers_citing[max_pagerank])

pagerank_values = list(pageranks.values())

plt.hist(pagerank_values)
plt.axvline(x=pageranks[min_pagerank], color='red', label='Min PageRank')
plt.axvline(x=pageranks[max_pagerank], color='black', label='Max PageRank')

plt.title('Distribution of PageRank Scores')
plt.xlabel('PageRank Score')
plt.ylabel('Frequency')
plt.legend()


# Combining TF-IDF with PageRank
def score_ntn_nnn_pagerank(query_terms, document_id, pagerank_score_weight=0.7):
    tfidf_score = 0
    pagerank_score = get_pagerank_score(document_id)

    for term in query_terms:
        tfidf_score += tfidf(term, document_id)

    score = (1 - pagerank_score_weight) * tfidf_score + pagerank_score_weight * pagerank_score

    return score


# PageRank-enhanced search demo
def query_ntn_nnn_pagerank(query_string):
    query = preprocess(tokenize(query_string))

    c_documents = or_query(query, inverted_index)

    r_documents = [(doc_id, score_ntn_nnn_pagerank(query, doc_id)) for doc_id in c_documents]
    r_documents.sort(key=lambda x: x[1], reverse=True)

    for doc_id, score in r_documents[:10]:
        display_summary(doc_id, extra_text=f'Score: {score}')

        
        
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
