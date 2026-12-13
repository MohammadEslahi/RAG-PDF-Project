import os
import dotenv
from pypdf import PdfReader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from openai import OpenAI


dotenv.load_dotenv()

pdf_reader = PdfReader('symptoms.pdf')

all_docs = []
all_chunks = []

for page in pdf_reader.pages:
    all_docs.append(page.extract_text())

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1100, chunk_overlap=100)

for index, doc in enumerate(all_docs):
    splitter = text_splitter.split_text(doc)
    for chunk in splitter:
        all_chunks.append({'text':chunk, 'page':index+1})

vectorstore = Chroma.from_texts(
    embedding=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2'),
    metadatas=[{'page':chunk['page']} for chunk in all_chunks],
    texts=[chunk['text'] for chunk in all_chunks]
)

question = input('ask a medical question: ')

search_results = vectorstore.similarity_search(question, k=2)

client = OpenAI(base_url='https://api.groq.com/openai/v1', api_key=os.getenv('GROQ_API_KEY'))

response = client.chat.completions.create(
    model='openai/gpt-oss-120b',
    messages=[{'role':'user', 'content': f"give one-sentence answers and only from: {' '.join([search_result.page_content for search_result in search_results])} based on user question {question}"}]
)

print(response.choices[0].message.content)