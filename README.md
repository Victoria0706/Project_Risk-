## Risk Register from Different Projects 
rom spacy.lang.en.stop_words import STOP_WORDS

spacy_nlp = spacy.load('en_core_web_sm') 

## Create a list to Remove Punctuations and Stopwords
punctuations = string.punctuation
stop_words = spacy.lang.en.stop_words.STOP_WORDS

## Function for Data Cleaning and Processing
# This can be further enhanced by adding/ removing reg-exps as desired.

def spacy_tokenizer(sentence):
 
    #remove distracting single quotes
    sentence = re.sub('\'','',sentence)

    #remove digits adnd words containing digits
    sentence = re.sub('\w*\d\w*','',sentence)

    #replace extra spaces with single space
    sentence = re.sub(' +',' ',sentence)

    #remove unwanted lines starting from special charcters
    sentence = re.sub(r'\n: \'\'.*','',sentence)
    sentence = re.sub(r'\n!.*','',sentence)
    sentence = re.sub(r'^:\'\'.*','',sentence)
    
    #remove non-breaking new line characters
    sentence = re.sub(r'\n',' ',sentence)
    
    #remove punctunations
    sentence = re.sub(r'[^\w\s]',' ',sentence)
    
    #creating token object
    tokens = spacy_nlp(sentence)
    
    #lower, strip and lemmatize
    tokens = [word.lemma_.lower().strip() if word.lemma_ != "-PRON-" else word.lower_ for word in tokens]
    
    #remove stopwords, and exclude words less than 2 characters
    tokens = [word for word in tokens if word not in stop_words and word not in punctuations and len(word) > 2]
    
    #return tokens
    return tokens
print ('Cleaning and Tokenizing...')
%time data['Risk_Description_tokenized'] = data['Risk_Description'].map(lambda x: spacy_tokenizer(x))


risk_description = data['Risk_Description_tokenized']


pd.set_option('display.max_rows',None)
pd.set_option('display.max_columns',None)
pd.set_option('display.max_colwidth' ,None) 

from gensim import corpora
import dictionary 

#creating term dictionary
%time dictionary = corpora.Dictionary(risk_new)

#filter out terms which occurs in less than 4 documents and more than 20% of the documents.
#NOTE: Since we have smaller dataset, we will keep this commented for now.

#dictionary.filter_extremes(no_below=4, no_above=0.2)

#list of few which which can be further removed
from nltk.corpus import stopwords
Stop_words = stopwords.words('english')
stop_ids = [dictionary.token2id[stopword] for stopword in stoplist if stopword in dictionary.token2id]
dictionary.filter_tokens(stop_ids)

corpus = [dictionary.doc2bow(desc) for desc in risk_new]
word_frequencies = [[(dictionary[id], frequency) for id, frequency in line] for line in corpus[0:3]]


import gensim

risk_tfidf_model = gensim.models.TfidfModel(corpus, id2word=dictionary)
risk_lsi_model = gensim.models.LsiModel(risk_tfidf_model[corpus], id2word=dictionary, num_topics=300)

#Serialize and Store the corpus locally for easy retrival whenver required.
gensim.corpora.MmCorpus.serialize('risk_tfidf_model_mm', risk_tfidf_model[corpus])
gensim.corpora.MmCorpus.serialize('risk_lsi_model_mm',risk_lsi_model[risk_tfidf_model[corpus]])

#Load the indexed corpus
risk_tfidf_corpus = gensim.corpora.MmCorpus('risk_tfidf_model_mm')
risk_lsi_corpus = gensim.corpora.MmCorpus('risk_lsi_model_mm')

#Load the MatrixSimilarity
from gensim.similarities import MatrixSimilarity
risk_index = MatrixSimilarity(risk_lsi_corpus, num_features = risk_lsi_corpus.num_terms)

from operator import itemgetter

def search_similar_risk(search_term):

    query_bow = dictionary.doc2bow(spacy_tokenizer(search_term))
    query_tfidf = risk_tfidf_model[query_bow]
    query_lsi = risk_lsi_model[query_tfidf]

    risk_index.num_best = 10000

    risk_list = risk_index[query_lsi]

    risk_list.sort(key=itemgetter(1), reverse=True)
    risk_names = []

    for j, risk in enumerate(risk_list):

        risk_names.append (
            {
                'Relevance': round((risk[1] * 100),2),
                'Risk Cause ': df_risk['Risk_Description'][risk[0]],
                'Risk Description': df_risk['Risk_Description'][risk[0]]
            }

        )
        if j == (risk_index.num_best-1):
            break

    return pd.DataFrame(risk_names, columns=['Relevance','Risk Description'])
    pd.set_option('display.max_colwidth' ,None) 

  ## Search for Risk Title that are Related to Below Search Parameters
search_similar_risk('communication')
