from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

def process_handbook(pdf_path):
    print(" Loading PDF...")
    
    loader = PyPDFLoader(pdf_path)
    pages = loader.load_and_split()

    print(f" Loaded.. {len(pages)} pages")

    print("🧠 Creating LOCAL embeddings (FREE)...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(pages, embeddings)

    vectorstore.save_local("dermatology_index")

    print(" DONE! AI brain created.")

# USE YOUR EXACT FILE PATH
process_handbook(r"D:\Summer\AI_Hair_System\Oxford_Handbook_Dermatology.pdf")