"""
Search Engine Evaluation Metrics

Compares academic search results using inter-annotator agreement and precision-at-k evaluation.

Run from the repository root after placing the required data files in data/raw/.
"""


# Search Engine Evaluation Metrics

# Cohen's Kappa
from sklearn.metrics import cohen_kappa_score

a1=[1,0,1,0,1,0,1,0]

a2=[1,0,1,0,1,0,1,1]

cohen_kappa_score(a1, a2)

cohen_kappa_score(a1, a1)

a3=[1,0,1,0,1,1,0,1]

cohen_kappa_score(a1, a3)

a4=[1,0,0,1,0,1,0,1]

cohen_kappa_score(a1, a4)

a5=[0,1,0,1,0,1,0,1]

cohen_kappa_score(a1, a5)

a6=[1,1,1,1,1,1,1,1]
a7=[1,1,1,1,1,1,1,1]

cohen_kappa_score(a6, a7)

a8=[1,1,1,1,1,1,0,1]
a9=[1,1,1,1,1,1,1,0]

cohen_kappa_score(a8, a9)


# Results and Assessments
urls = [
    'https://en.wikipedia.org/wiki/Information_retrieval/',  # 1st result
    'http://www.dictionary.com/browse/information',          # 2nd result
    'https://nlp.stanford.edu/IR-book/'                      # ...
]

my_assessment = [1, 0, 1]
another_assessment = [0, 0, 1]

from IPython.display import display, HTML

def display_results(urls, assessment1=None, assessment2=None):
    lines = []
    lines.append('<table>')
    header = '<tr><th>#</th><th>Result URL</th>'
    if (assessment1):
        header += '<th>Assessment 1</th>'
    if (assessment2):
        header += '<th>Assessment 2</th>'
    header += '</tr>'
    lines.append(header)
    i = 0
    for url in urls:
        show_url = url
        if (len(url) > 80):
            show_url = url[:75] + '...'
        line = '<tr><td>{}</td><td><a href="{:s}">{:s}</a></td>'.format(i+1, url, show_url)
        if (assessment1):
            if (assessment1[i] == 0):
                line += '<td><em>Not relevant</em></td>'
            else:
                line += '<td><strong>Relevant</strong></td>'
        if (assessment2):
            if (assessment2[i] == 0):
                line += '<td><em>Not relevant</em></td>'
            else:
                line += '<td><strong>Relevant</strong></td>'
        line += '</tr>'
        lines.append(line)
        i = i+1
    lines.append('</table>')
    display( HTML(''.join(lines)) )

print("Just a list of URLs:")
display_results(urls)

print("With one assessment:")
display_results(urls, my_assessment)

print("With two assessments:")
display_results(urls, my_assessment, another_assessment)


# Information need and relevance criteria

# Academic search result collection
# Search result URLs collected for the evaluation

urls_google = ['https://www.mdpi.com/1660-4601/17/10/3499', 
              'https://dl.acm.org/doi/abs/10.1145/2207676.2208600', 
              'https://www.tandfonline.com/doi/abs/10.2147/NSS.S253375', 
              'https://www.sciencedirect.com/science/article/pii/S0165178119317408', 
              'https://akjournals.com/abstract/journals/2006/7/2/article-p466.xml',
              'https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7554597/',
              'https://dl.acm.org/doi/abs/10.1145/3264911',
              'https://www.mdpi.com/1660-4601/18/16/8291',
              'https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0214769',
              'https://iopscience.iop.org/article/10.1088/0967-3334/34/7/R29/meta']

urls_semantic = ['https://www.semanticscholar.org/paper/The-impact-of-bedtime-technology-use-on-sleep-and-Alshareef/f7a162a4fab84c0b8ad0d84c048e6823d1afa673',
                 'https://www.semanticscholar.org/paper/Youths%E2%80%99-Habitual-Use-of-Smartphones-Alters-Sleep-a-Li-Fu/db94eb5aff47391f897e20da91902a4d413001e3',
                 'https://www.semanticscholar.org/paper/Prevalence-of-smart-phone-addiction-and-its-impact-Gupta-Kujur/26536b3c9b2dd7e747705f28a86145dd91e3a1c2',
                 'https://www.semanticscholar.org/paper/Association-between-quality-of-sleep-and-screen-the-Bani-Issa-Radwan/dfd97918cca4f8e9785e6333684594969e81ef8b',
                 'https://www.semanticscholar.org/paper/The-impact-of-the-COVID-19-pandemic-on-and-sleep-of-Oliveira-Castro/61bfdb21a91331f0210b9b7299df1dacfa2db09c',
                 'https://www.semanticscholar.org/paper/Sleep-and-Military-Leaders%3A-Examining-the-Values%2C-Petrofsky-Heffernan/ae8bbfc897669c16b60476ab13fbd9fa52c0576b',
                 'https://www.semanticscholar.org/paper/Relationship-of-Sleep-Quality-and-Oxidative-Stress-Malik-Rafli/dddb8dc0ee7df2ab97c2c856bd170654d5cbe6a6',
                 'https://www.semanticscholar.org/paper/Technostress-from-Smartphone-Use-and-Its-Impact-on-Yao-Wang/c778f1703e2bf65b3a2f339e25ccfea6b7b4a083',
                 'https://www.semanticscholar.org/paper/The-Impact-of-Mobile-Devices-on-Sleep-Quality-among-Al-Muhaydib-Al-Tulihi/9bdeed711612745303106f4b0329983867c683c1',
                 'https://www.semanticscholar.org/paper/Impact-of-a-Pharmacist-Led-Intensive-Care-Unit-on-Andrews-Louzon/9dd76e610175980c87a93eedc32fb78c35c6cfc1']

#urls_pubmed = ...

# Call display_results here
display_results(urls_google, "Google Scholar Results")
display_results(urls_semantic, "Semantic Scholar Results")


# Independent relevance assessments
# 0 = not relevant; 1 = relevant

assessment1_google = [1, 0, 1, 1, 1, 1, 1, 0, 1, 0]
assessment1_semantic = [1, 1, 1, 0, 0, 0, 0, 1, 1, 1]

assessment2_google = [1, 1, 1, 1, 1, 1, 0, 1, 0, 0]
assessment2_semantic = [1, 1, 1, 1, 0, 0, 0, 1, 1, 0]

display_results(urls_google, assessment1_google, assessment2_google)
display_results(urls_semantic, assessment1_semantic, assessment2_semantic)


# Cohen's kappa agreement score
kappa_google = cohen_kappa_score(assessment1_google, assessment2_google)
kappa_semantic = cohen_kappa_score(assessment1_semantic, assessment2_semantic)



print("Kappa for Google Scholar:", kappa_google)
print("Kappa for Semantic Scholar:", kappa_semantic)


# Precision@10 comparison
def precision_at_n(assessment_list, n):
    relevant_count = sum(assessment_list[:n])
    return relevant_count / n if n > 0 else 0

precision_google_assessor1 = precision_at_n(assessment1_google, 10)
precision_google_assessor2 = precision_at_n(assessment2_google, 10)
precision_semantic_assessor1 = precision_at_n(assessment1_semantic, 10)
precision_semantic_assessor2 = precision_at_n(assessment2_semantic, 10)

print("Precision@10 for Google Scholar Assessor 1:", precision_google_assessor1)
print("Precision@10 for Google Scholar Assessor 2:", precision_google_assessor2)
print("Precision@10 for Semantic Scholar Assessor 1:", precision_semantic_assessor1)
print("Precision@10 for Semantic Scholar Assessor 2:", precision_semantic_assessor2)
