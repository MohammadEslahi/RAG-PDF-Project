from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


reader = PdfReader('symptoms.pdf')

documents = []

for index, page in enumerate(reader.pages):
    documents.append(reader.pages[index].extract_text())

empty_page_counter = 0
for doc in documents:
    if not doc:
        empty_page_counter += 1


text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1100, chunk_overlap = 100)


all_chunks = []

for index, doc in enumerate(documents):
    x = text_splitter.split_text(doc)
    for chunk in x:
        all_chunks.append(
            {'text':chunk, 'page': index+1}
        )


embeddings = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')

chunk_embeddings = []

for chunk in all_chunks:
    vector = embeddings.embed_query(chunk['text'])
    chunk_embeddings.append(vector)

question = input('ask me a medical question: ')

question_embedding = embeddings.embed_query(question)


texts = [chunk['text'] for chunk in all_chunks]
metadatas = [{'page':chunk['page']} for chunk in all_chunks]

vectorstore = Chroma.from_texts(texts=texts,metadatas=metadatas,embedding=embeddings)

results = vectorstore.similarity_search(question ,k=3)


context = '\n\n'.join([result.page_content for result in results])

prompt = f'''Answer the question based only on the following context:{context}, question:{question}'''


client = OpenAI(api_key=os.getenv('GROQ_API_KEY'), base_url='https://api.groq.com/openai/v1')


response = client.chat.completions.create(
    model = 'openai/gpt-oss-120b',
    messages = [
        {'role':'user', 'content': prompt}
    ]
)

print(response.choices[0].message.content)