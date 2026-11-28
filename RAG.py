from pypdf import PdfReader

reader = PdfReader('symptoms.pdf')

print(len(reader.pages))
# print(reader.pages[0].extract_text())