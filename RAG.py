from pypdf import PdfReader

reader = PdfReader('symptoms.pdf')

# print(reader.pages[0].extract_text())
# print(reader.pages[0].extract_text())

documents = []

for index, page in enumerate(reader.pages):
    documents.append(reader.pages[index].extract_text())

print(len(documents))
print(len(documents[0]))