from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


reader = PdfReader('symptoms.pdf')

# print(reader.pages[0].extract_text())
# print(reader.pages[0].extract_text())

documents = []

for index, page in enumerate(reader.pages):
    documents.append(reader.pages[index].extract_text())

# print(len(documents))
# print(len(documents[0]))

empty_page_counter = 0
for doc in documents:
    if not doc:
        empty_page_counter += 1
# print(empty_page_counter)


text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1100, chunk_overlap = 100)

# chunks = text_splitter.split_text(documents)

# print(len(chunks))
# print(len(chunks[0]))
# print(chunks[0])

all_chunks = []

for index, doc in enumerate(documents):
    x = text_splitter.split_text(doc)
    for chunk in x:
        all_chunks.append(
            {'text':chunk, 'page': index+1}
        )

# print(all_chunks[0])
# print(len(all_chunks))
# print(all_chunks[0]['text'])
# print(all_chunks[-1]['page'])

embeddings = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')

chunk_embeddings = []

for chunk in all_chunks:
    vector = embeddings.embed_query(chunk['text'])
    chunk_embeddings.append(vector)

question = input('ask me a medical question: ')

question_embedding = embeddings.embed_query(question)

# print(question_embedding)
# print(len(all_chunks))
# print(len(chunk_embeddings))
# print(len(vector))

texts = [chunk['text'] for chunk in all_chunks]
metadatas = [{'page':chunk['page']} for chunk in all_chunks]

vectorstore = Chroma.from_texts(texts=texts,metadatas=metadatas,embedding=embeddings)

results = vectorstore.similarity_search(question ,k=3)

# for result in results:
#     print(result.page_content)
#     print(result.metadata)
#     print('-------------')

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