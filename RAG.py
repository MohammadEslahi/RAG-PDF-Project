from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter



reader = PdfReader('symptoms.pdf')

# print(reader.pages[0].extract_text())
# print(reader.pages[0].extract_text())

documents = []

for index, page in enumerate(reader.pages):
    documents.append(reader.pages[index].extract_text())

print(len(documents))
print(len(documents[0]))

empty_page_counter = 0
for doc in documents:
    if not doc:
        empty_page_counter += 1
print(empty_page_counter)


text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1100, chunk_overlap = 100)

# chunks = text_splitter.split_text(documents)

# print(len(chunks))
# print(len(chunks[0]))
# print(chunks[0])

all_chunks = []

for doc in documents:
    x = text_splitter.split_text(doc)
    all_chunks.extend(x)