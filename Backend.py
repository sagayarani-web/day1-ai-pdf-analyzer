
import fitz
import chromadb
from sentence_transformers import SentenceTransformer

# Load free embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create local ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="study_materials"
)

# Extract PDF text
def extract_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []

    for page_number, page in enumerate(doc, start=1):
        pages.append({
            "text": page.get_text(),
            "page": page_number
        })

    return pages

# Split text into chunks
def create_chunks(pages, chunk_size=500, overlap=50):
    chunks = []
    metadata = []
    ids = []

    for page in pages:
        words = page["text"].split()
        start = 0
        index = 0

        while start < len(words):
            chunk = " ".join(words[start:start + chunk_size])

            if chunk.strip():
                chunks.append(chunk)
                metadata.append({"page": page["page"]})
                ids.append(f"page_{page['page']}_chunk_{index}")

            index += 1
            start += chunk_size - overlap

    return chunks, metadata, ids

# Generate embeddings and save
def store_embeddings(chunks, metadata, ids):
    embeddings = model.encode(chunks).tolist()

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadata
    )

    print("Embeddings saved successfully!")

# Main program
if __name__ == "__main__":
    pdf_path = "sample.pdf"

    pages = extract_pdf(pdf_path)

    chunks, metadata, ids = create_chunks(pages)

    print("Total chunks:", len(chunks))

    if chunks:
        store_embeddings(chunks, metadata, ids)
        print("Backend setup completed!")
    else:
        print("No text found in PDF.")
