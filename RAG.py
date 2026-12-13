from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


text_splitter = RecursiveCharacterTextSplitter(chunk_size=1100, chunk_overlap=100)

pdf_reader = PdfReader('symptoms.pdf')

all_docs = []
all_chunks = []

for page in pdf_reader.pages:
    all_docs.append(page.extract_text())

for index, doc in enumerate(all_docs):
    splitter = text_splitter.split_text(doc)
    for chunk in splitter:
        all_chunks.append({'text':chunk, 'page':index+1})

embedder = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

question = input('ask me a medical question: ')

texts = [chunk['text'] for chunk in all_chunks]

metadatas = [{'page':chunk['page']} for chunk in all_chunks]

vectorstore = Chroma.from_texts(metadatas=metadatas, texts=texts, embedding=embedder)

results = vectorstore.similarity_search(question, k=2)

context = '\n\n'.join([result.page_content for result in results])

prompt = f'give one-sentnce answers based on only these context: {context}. question={question}'

client = OpenAI(base_url='https://api.groq.com/openai/v1', api_key=os.getenv('GROQ_API_KEY'))

response = client.chat.completions.create(model='openai/gpt-oss-120b', messages=[{'role':'user', 'content':prompt}])

print(response.choices[0].message.content)