from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter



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

print(all_chunks[0])
# print(len(all_chunks))
# print(len(all_chunks[0]))
# print(len(all_chunks[-1]))