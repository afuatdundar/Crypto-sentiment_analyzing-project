import fitz
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
import numpy as np
import os
import json

class PDFRetrievalAgent:
    def __init__(self, pdf_dir: str, model_name: str = "sentence-transformers/distiluse-base-multilingual-cased-v1", chunk_size: int = 500, chunk_overlap: int = 100):
        self.pdf_dir = pdf_dir
        self.model = SentenceTransformer(model_name)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.index = None
        self.chunks_metadata = [] # Stores {'text': ..., 'source': ..., 'page': ..., 'chunk_id': ...}
        self.index_path = "faiss_index.bin"
        self.metadata_path = "chunks_metadata.json"

    def _extract_text_from_pdf(self, pdf_path: str):
        """Extracts text from a single PDF file."""
        text = ""
        try:
            doc = fitz.open(pdf_path)
            for page_num in range(doc.page_count):
                page = doc.load_page(page_num)
                text += page.get_text() + "\n" # Add newline for better separation between pages
            doc.close()
        except Exception as e:
            print(f"Error extracting text from {pdf_path}: {e}")
        return text

    def _chunk_text(self, text: str, source: str, page_number: int = None):
        """Splits text into smaller, overlapping chunks."""
        chunks = []
        start = 0
        chunk_id_counter = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append({
                'text': chunk,
                'source': source,
                'page': page_number if page_number is not None else 'N/A',
                'chunk_id': chunk_id_counter
            })
            start += self.chunk_size - self.chunk_overlap
            chunk_id_counter += 1
        return chunks

    def _create_embeddings(self, texts: list):
        """Creates embeddings for a list of texts."""
        return self.model.encode(texts, show_progress_bar=True)

    def process_pdfs(self): # Removed index_path and metadata_path parameters
        """
        Processes all PDFs in the specified directory, creates embeddings,
        builds a FAISS index, and saves the index and metadata.
        """
        all_chunks = []
        # Ensure the pdf_dir exists
        if not os.path.exists(self.pdf_dir):
            print(f"PDF directory not found: {self.pdf_dir}")
            return

        for filename in os.listdir(self.pdf_dir):
            if filename.endswith(".pdf"):
                pdf_path = os.path.join(self.pdf_dir, filename)
                print(f"Processing {filename}...")
                doc = fitz.open(pdf_path)
                for i, page in enumerate(doc):
                    page_text = page.get_text()
                    # Pass page_number (1-indexed) to _chunk_text
                    file_chunks = self._chunk_text(page_text, filename, page_number=i + 1)
                    all_chunks.extend(file_chunks)
                doc.close()

        if not all_chunks:
            print(f"No text extracted from PDFs in {self.pdf_dir}. Index not created.")
            return

        self.chunks_metadata = all_chunks
        chunk_texts = [chunk['text'] for chunk in all_chunks]
        embeddings = self._create_embeddings(chunk_texts)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(embeddings).astype('float32'))

        faiss.write_index(self.index, self.index_path) # Use instance variable
        with open(self.metadata_path, 'w', encoding='utf-8') as f: # Use instance variable
            json.dump(self.chunks_metadata, f, ensure_ascii=False, indent=4)
        print(f"FAISS index saved to {self.index_path}")
        print(f"Chunks metadata saved to {self.metadata_path}")

    def load_index(self): # Removed index_path and metadata_path parameters
        """Loads a pre-built FAISS index and its metadata."""
        try:
            print(f"DEBUG: Attempting to load FAISS index from: {self.index_path}")
            self.index = faiss.read_index(self.index_path) # Use instance variable
            print(f"DEBUG: Attempting to load metadata from: {self.metadata_path}")
            with open(self.metadata_path, 'r', encoding='utf-8') as f: # Use instance variable
                self.chunks_metadata = json.load(f)
            print(f"FAISS index loaded from {self.index_path}")
            print(f"Chunks metadata loaded from {self.metadata_path}")
            return True
        except Exception as e:
            print(f"Error loading index or metadata from {self.pdf_dir}: {e}")
            return False

    def retrieve_info(self, query: str, k: int = 5):
        """
        Performs a semantic search on the FAISS index using the query.
        Returns the top K most relevant chunks.
        """
        if self.index is None:
            print("FAISS index not loaded. Please call process_pdfs() or load_index() first.")
            return []

        query_embedding = self.model.encode([query]).astype('float32')
        
        # 1. Identify Source in Query
        identified_source = None
        if "Kripto Kemal" in query:
            identified_source = "kriptokemal"
        elif "KriptoTeknik" in query:
            identified_source = "KriptoTeknik"

        filtered_chunks_metadata = []
        if identified_source:
            # 2. Filter Chunks based on identified source
            for chunk in self.chunks_metadata:
                # Case-insensitive comparison for filenames
                if identified_source.lower() in chunk['source'].lower():
                    filtered_chunks_metadata.append(chunk)
            
            if not filtered_chunks_metadata:
                print(f"No chunks found for source: {identified_source}. Performing search on all chunks.")
                filtered_chunks_metadata = self.chunks_metadata
        else:
            filtered_chunks_metadata = self.chunks_metadata

        # Determine which index to use for search
        current_index = self.index
        current_chunks_for_indexing = self.chunks_metadata
        
        if identified_source and filtered_chunks_metadata != self.chunks_metadata:
            # 3. Rebuild Temporary Index (if filtered)
            print(f"Building temporary index for source: {identified_source}")
            filtered_chunk_texts = [chunk['text'] for chunk in filtered_chunks_metadata]
            
            if not filtered_chunk_texts:
                print("No text in filtered chunks. Cannot build temporary index.")
                return []

            filtered_embeddings = self.model.encode(filtered_chunk_texts).astype('float32')
            dimension = filtered_embeddings.shape[1]
            temp_index = faiss.IndexFlatL2(dimension)
            temp_index.add(np.array(filtered_embeddings))
            current_index = temp_index
            current_chunks_for_indexing = filtered_chunks_metadata

        # Step 1: Fetch a larger number of candidates from the determined index
        initial_k = k * 3
        distances, indices = current_index.search(query_embedding, initial_k)

        initial_candidates = []
        for i, idx in enumerate(indices[0]):
            if idx < len(current_chunks_for_indexing): # Ensure index is within bounds
                chunk = current_chunks_for_indexing[idx]
                initial_candidates.append({
                    'text': chunk['text'],
                    'source': chunk['source'],
                    'page': chunk['page'],
                    'chunk_id': chunk['chunk_id'],
                    'distance': distances[0][i] # Keep original distance for reference if needed
                })
        
        # Step 2: Create (query, chunk_text) pairs for CrossEncoder
        cross_encoder_pairs = [[query, candidate['text']] for candidate in initial_candidates]
        
        # Step 3: Get scores from CrossEncoder
        cross_encoder_scores = self.cross_encoder.predict(cross_encoder_pairs)
        
        # Step 4: Sort candidates based on cross-encoder scores
        # Pair candidates with their scores and sort in descending order
        scored_candidates = sorted(zip(initial_candidates, cross_encoder_scores), key=lambda x: x[1], reverse=True)
        
        # Step 5: Return the top k chunks from the re-ranked list
        re_ranked_results = []
        for i in range(min(k, len(scored_candidates))):
            chunk, score = scored_candidates[i]
            chunk['re_rank_score'] = float(score) # Add the re-rank score to the chunk
            re_ranked_results.append(chunk)
            
        return re_ranked_results

if __name__ == "__main__":
    # Example usage
    pdf_folder = "cryptoyoutube/"
    retrieval_agent = PDFRetrievalAgent(pdf_folder)

    # Process PDFs and create index (run once or when new PDFs are added)
    # retrieval_agent.process_pdfs()

    # Load index (if already processed)
    if retrieval_agent.load_index():
        test_query = "Bitcoin hakkında şuan görüşler nasıl?"
        print(f"\nRetrieving information for query: '{test_query}'")
        relevant_chunks = retrieval_agent.retrieve_info(test_query, k=3)

        if relevant_chunks:
            for i, chunk in enumerate(relevant_chunks):
                print(f"\n--- Retrieved Chunk {i+1} ---")
                print(f"Source: {chunk['source']}, Chunk ID: {chunk['chunk_id']}")
                print(f"Distance: {chunk['distance']:.4f}")
                print(f"Content: {chunk['text'][:200]}...") # Print first 200 chars
        else:
            print("No relevant chunks found.")
    else:
        print("Failed to load index. Please run process_pdfs() first.")
