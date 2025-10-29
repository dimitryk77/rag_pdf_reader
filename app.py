import os
import io
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
import logging

# PDF processing
import fitz # PyMuPDF

# LangChain components
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain.docstore.document import Document # Needed to add metadata

# Load environment variables
load_dotenv()

# --- Configuration ---
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found in environment variables. Please set it in .env")

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Flask App Setup ---
app = Flask(__name__)
CORS(app)

# --- In-Memory Storage ---
# Single vector store for all documents
combined_vector_store = None
DATA_FOLDER = "data"
processed_filenames = [] # Keep track of filenames processed

# --- LangChain Setup ---
embeddings = OpenAIEmbeddings()
llm = ChatOpenAI(temperature=0.7, model_name="gpt-4o")

# Update prompt to reflect multiple documents might be used
prompt_template = """Use the following pieces of context from one or more documents to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer. Provide a concise answer.

Context:
{context}

Question: {question}
Helpful Answer:"""
QA_PROMPT = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

# Load the QA chain (input_variables adjusted)
qa_chain = load_qa_chain(llm, chain_type="stuff", prompt=QA_PROMPT)

# --- PDF Processing Function (Modified to add metadata) ---
def process_pdf_from_path(file_path, filename):
    """Extracts text, chunks it, creates Documents with metadata, and returns a temporary vector store."""
    try:
        with open(file_path, "rb") as f:
            file_stream = io.BytesIO(f.read())

        doc = fitz.open(stream=file_stream, filetype="pdf")
        full_text = ""
        for page_num, page in enumerate(doc):
            full_text += f"\n--- Page {page_num + 1} ---\n" + page.get_text()
        doc.close()

        if not full_text.strip():
            logging.warning(f"Could not extract text from '{filename}'. Skipping.")
            return None

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        # Split text first
        chunks = text_splitter.split_text(text=full_text)

        if not chunks:
             logging.warning(f"Failed to split document '{filename}' into chunks. Skipping.")
             return None

        # Create LangChain Document objects with metadata (filename)
        documents = [Document(page_content=chunk, metadata={"source": filename}) for chunk in chunks]

        # Create a temporary FAISS store for THIS document's chunks
        temp_vector_store = FAISS.from_documents(documents, embedding=embeddings)
        logging.info(f"Successfully processed '{filename}' into temporary store.")
        return temp_vector_store

    except Exception as e:
        logging.error(f"Error processing PDF {filename}: {e}")
        return None

# --- Function to Load and Merge Documents on Startup ---
def load_and_merge_documents():
    global combined_vector_store
    global processed_filenames
    logging.info(f"Scanning for PDF documents in '{DATA_FOLDER}/'...")
    if not os.path.exists(DATA_FOLDER):
        logging.warning(f"Data folder '{DATA_FOLDER}' not found. No documents loaded.")
        os.makedirs(DATA_FOLDER)
        logging.info(f"Created '{DATA_FOLDER}' directory.")
        return

    temp_stores = []
    processed_filenames.clear() # Reset list for this run

    for filename in os.listdir(DATA_FOLDER):
        if filename.lower().endswith('.pdf'):
            file_path = os.path.join(DATA_FOLDER, filename)
            logging.info(f"Processing '{filename}'...")
            vs = process_pdf_from_path(file_path, filename)
            if vs:
                temp_stores.append(vs)
                processed_filenames.append(filename) # Add to list of successful files
            else:
                 logging.warning(f"Failed to process '{filename}'.")

    if not temp_stores:
        logging.warning("No PDF documents were successfully processed. Combined store not created.")
        return

    # Initialize the combined store with the first temp store
    logging.info("Merging processed documents into combined vector store...")
    combined_vector_store = temp_stores[0]

    # Merge remaining stores if any
    if len(temp_stores) > 1:
        for store in temp_stores[1:]:
            try:
                combined_vector_store.merge_from(store)
                logging.debug(f"Merged store") # Debug log
            except Exception as e:
                 logging.error(f"Error merging vector store: {e}")
                 # Decide how to handle merge errors - maybe skip or stop?

    logging.info(f"Finished merging. Combined vector store contains data from {len(processed_filenames)} document(s): {', '.join(processed_filenames)}")


# --- API Endpoints ---

@app.route('/')
def serve_index():
    return send_from_directory('.', 'index.html')

# Endpoint to confirm readiness and list processed files
@app.route('/status', methods=['GET'])
def get_status():
    is_ready = combined_vector_store is not None
    return jsonify({
        "ready": is_ready,
        "processed_documents": processed_filenames
    }), 200


# Endpoint to ask questions against the combined store
@app.route('/ask', methods=['POST'])
def ask_question():
    global combined_vector_store
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    if combined_vector_store is None:
        return jsonify({"error": "Vector store is not initialized. No documents processed successfully."}), 503 # Service Unavailable

    data = request.get_json()
    question = data.get('question')

    if not question:
        return jsonify({"error": "Missing 'question' in request"}), 400

    try:
        logging.info(f"Searching combined store for question: '{question[:50]}...'")
        # Search the combined store, retrieve documents with metadata
        docs_with_scores = combined_vector_store.similarity_search_with_score(query=question, k=5) # Get top 5

        # Optional: Filter low-scoring results if needed
        # relevant_docs = [doc for doc, score in docs_with_scores if score < 0.7] # Example threshold

        relevant_docs = [doc for doc, score in docs_with_scores] # Keep all for now

        if not relevant_docs:
             logging.info("No relevant chunks found in combined store.")
             return jsonify({"answer": "Could not find relevant information in the loaded documents to answer that question."}), 200

        # Include source info in the context for the LLM
        context_str = "\n\n".join([f"Source: {doc.metadata.get('source', 'Unknown')}\nContent: {doc.page_content}" for doc in relevant_docs])

        logging.info(f"Found {len(relevant_docs)} relevant chunks.")

        # Run the QA chain - note: prompt doesn't explicitly use doc_name anymore
        response = qa_chain.invoke(
            {"input_documents": relevant_docs, "question": question}
             # Pass context string directly if chain_type='stuff' expects it
             # Alternatively, ensure the prompt correctly uses the 'source' from metadata
        )

        answer = response.get("output_text", "Sorry, I couldn't generate an answer.")
        logging.info(f"Generated answer: '{answer[:100]}...'")

        # Optionally add source info to the answer payload
        sources = list(set([doc.metadata.get('source', 'Unknown') for doc in relevant_docs]))

        return jsonify({"answer": answer, "sources": sources}), 200

    except Exception as e:
        logging.error(f"Error during question answering: {e}")
        return jsonify({"error": f"An error occurred while answering the question: {str(e)}"}), 500

# --- Load documents and Run the App ---
if __name__ == '__main__':
    load_and_merge_documents() # Process PDFs before starting the server
    app.run(host='0.0.0.0', port=5001, debug=True)


