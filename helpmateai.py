# HELP MATE AI PROJECT EXPLAINED

"""
This project implements a semantic search system on insurance policy documents using OpenAI embeddings,
ChromaDB for vector storage, and a cross-encoder for reranking results. It enables a user to ask natural
language questions and retrieve contextually relevant document passages with citations.
"""

import pdfplumber                     # For extracting text and tables from PDF
from pathlib import Path               # For handling file paths
import pandas as pd                   # For manipulating structured data
from operator import itemgetter       # For sorting objects
import json                           # For table serialization
import tiktoken                       # For token counting (from OpenAI)
import openai                         # For accessing OpenAI APIs
import chromadb                       # For vector database
from sentence_transformers import CrossEncoder, util  # For reranking

# ===========================
# 2. MOUNT GOOGLE DRIVE
# ===========================
from google.colab import drive
# Mount your Google Drive to access PDFs and store Chroma DB data
drive.mount('/content/drive', force_remount=True)

single_pdf_path = '/content/drive/MyDrive/Gen_AI_Upgrad/Helpmate AI/Policy+Documents/HDFC-Life-Easy-Health-101N110V03-Policy-Bond-Single-Pay.pdf'

# Extract text and tables from one page (for inspection)
with pdfplumber.open(single_pdf_path) as pdf:
    single_page = pdf.pages[6]  # Access specific page
    text = single_page.extract_text()  # Extract text
    tables = single_page.extract_tables()  # Extract tables
    print(text)  # View raw text output
    print(tables[0])  # View one table if present



def check_bboxes(word, table_bbox):
    """Check if a word lies within a table bounding box."""
    l = word['x0'], word['top'], word['x1'], word['bottom']
    r = table_bbox
    return l[0] > r[0] and l[1] > r[1] and l[2] < r[2] and l[3] < r[3]

def extract_text_from_pdf(pdf_path):
    """
    Extracts text and table data from each page of a PDF, separating them
    and retaining their order to maintain contextual integrity.
    """
    p = 0
    full_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_no = f"Page {p+1}"
            tables = page.find_tables()
            table_bboxes = [t.bbox for t in tables]
            tables = [{'table': t.extract(), 'top': t.bbox[1]} for t in tables]
            non_table_words = [w for w in page.extract_words() if not any([check_bboxes(w, bbox) for bbox in table_bboxes])]

            lines = []
            for cluster in pdfplumber.utils.cluster_objects(non_table_words + tables, itemgetter('top'), tolerance=5):
                if 'text' in cluster[0]:
                    lines.append(' '.join([i['text'] for i in cluster]))
                elif 'table' in cluster[0]:
                    lines.append(json.dumps(cluster[0]['table']))
            full_text.append([page_no, " ".join(lines)])
            p += 1
    return full_text


pdf_path = "/content/drive/MyDrive/Gen_AI_Upgrad/Helpmate AI/Policy+Documents"
pdf_directory = Path(pdf_path)
data = []

for pdf_path in pdf_directory.glob("*.pdf"):
    print(f"...Processing {pdf_path.name}")
    extracted_text = extract_text_from_pdf(pdf_path)
    extracted_text_df = pd.DataFrame(extracted_text, columns=['Page No.', 'Page_Text'])
    extracted_text_df['Document Name'] = pdf_path.name
    data.append(extracted_text_df)
    print(f"Finished processing {pdf_path.name}")

print("All PDFs have been processed.")


insurance_pdfs_data = pd.concat(data, ignore_index=True)
insurance_pdfs_data['Text_Length'] = insurance_pdfs_data['Page_Text'].apply(lambda x: len(x.split(' ')))
insurance_pdfs_data = insurance_pdfs_data[insurance_pdfs_data['Text_Length'] >= 10]
insurance_pdfs_data['Metadata'] = insurance_pdfs_data.apply(lambda x: {'Policy_Name': x['Document Name'][:-4], 'Page_No.': x['Page No.']}, axis=1)


# Load API Key
with open("/content/drive/MyDrive/OpenAI_API_Key.txt", "r") as f:
    openai.api_key = ' '.join(f.readlines())

# ChromaDB setup
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
client = chromadb.PersistentClient()
embedding_function = OpenAIEmbeddingFunction(api_key=openai.api_key, model_name="text-embedding-ada-002")

# Create collection for insurance documents
insurance_collection = client.get_or_create_collection(name='RAG_on_Insurance', embedding_function=embedding_function)

# Add documents to Chroma
documents_list = insurance_pdfs_data["Page_Text"].tolist()
metadata_list = insurance_pdfs_data['Metadata'].tolist()
insurance_collection.add(
    documents=documents_list,
    ids=[str(i) for i in range(len(documents_list))],
    metadatas=metadata_list
)


cache_collection = client.get_or_create_collection(name='Insurance_Cache', embedding_function=embedding_function)


query = input("Enter your insurance query: ")
cache_results = cache_collection.query(query_texts=[query], n_results=1)

threshold = 0.2
if cache_results['distances'][0] == [] or cache_results['distances'][0][0] > threshold:
    results = insurance_collection.query(query_texts=[query], n_results=10)
    
    Keys = []
    Values = []
    for key, val in results.items():
        if val is None:
            continue
        for i in range(10):
            Keys.append(str(key)+str(i))
            Values.append(str(val[0][i]))

    cache_collection.add(documents=[query], ids=[query], metadatas=dict(zip(Keys, Values)))
    print("Not found in cache. Found in main collection.")
    result_dict = {'Metadatas': results['metadatas'][0], 'Documents': results['documents'][0], 'Distances': results['distances'][0], "IDs":results["ids"][0]}
else:
    print("Found in cache!")
    cache_result_dict = cache_results['metadatas'][0][0]
    ids, documents, distances, metadatas = [], [], [], []
    for key, value in cache_result_dict.items():
        if 'ids' in key: ids.append(value)
        elif 'documents' in key: documents.append(value)
        elif 'distances' in key: distances.append(value)
        elif 'metadatas' in key: metadatas.append(value)
    result_dict = {'IDs': ids, 'Documents': documents, 'Distances': distances, 'Metadatas': metadatas}

results_df = pd.DataFrame.from_dict(result_dict)

cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
cross_inputs = [[query, doc] for doc in results_df['Documents']]
cross_scores = cross_encoder.predict(cross_inputs)
results_df['Reranked_scores'] = cross_scores

# Top 3 results after reranking
top_3_RAG = results_df.sort_values(by='Reranked_scores', ascending=False)[["Documents", "Metadatas"]][:3]


def generate_response(query, top_docs):
    messages = [
        {"role": "system", "content": "You are a helpful assistant in the insurance domain."},
        {"role": "user", "content": f"""
            Answer the user query: '{query}' using these documents:
            {top_docs}

            - Use numbers or tables from the documents where needed.
            - Add policy name and page number from metadata as citations.
            - Only use relevant documents. Ignore irrelevant ones.
            - Format tables nicely if present.
        """}
    ]
    response = openai.chat.completions.create(model="gpt-3.5-turbo", messages=messages)
    return response.choices[0].message.content.split('\n')

# Print final answer
response = generate_response(query, top_3_RAG)
print("\n".join(response))
