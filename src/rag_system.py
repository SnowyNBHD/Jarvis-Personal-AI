#!/usr/bin/env python3
"""
RAG (Retrieval-Augmented Generation) System for Jarvis
Processes documents from a folder and provides retrieval capabilities
"""

import os
import json
import re
from pathlib import Path
from typing import List, Dict, Tuple
import hashlib
from datetime import datetime

# Document processing imports
import PyPDF2
import docx
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import numpy as np

class RAGSystem:
    def __init__(self, documents_folder: str = "documents", vector_db_path: str = "vector_db"):
        self.documents_folder = Path(documents_folder)
        self.vector_db_path = Path(vector_db_path)
        self.embeddings = None
        self.vector_store = None
        self.document_index = {}
        
        # Create folders if they don't exist
        self.documents_folder.mkdir(exist_ok=True)
        self.vector_db_path.mkdir(exist_ok=True)
        
        # Initialize embeddings
        self._initialize_embeddings()
        
        # Load or create vector store
        self._load_vector_store()
        
        # Load document index
        self._load_document_index()
    
    def _initialize_embeddings(self):
        """Initialize the embedding model"""
        try:
            # Use a lightweight embedding model
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            print("Embeddings initialized successfully")
        except Exception as e:
            print(f"Error initializing embeddings: {e}")
            print("Please install required packages: pip install sentence-transformers")
    
    def _load_vector_store(self):
        """Load existing vector store or create new one"""
        try:
            if (self.vector_db_path / "index.faiss").exists():
                self.vector_store = FAISS.load_local(
                    str(self.vector_db_path),
                    self.embeddings
                )
                print("Loaded existing vector database")
            else:
                print("No existing vector database found, will create new one")
        except Exception as e:
            print(f"Error loading vector store: {e}")
    
    def _load_document_index(self):
        """Load document index from JSON file"""
        index_file = self.vector_db_path / "document_index.json"
        if index_file.exists():
            try:
                with open(index_file, 'r', encoding='utf-8') as f:
                    self.document_index = json.load(f)
                print(f"Loaded document index with {len(self.document_index)} documents")
            except Exception as e:
                print(f"Error loading document index: {e}")
                self.document_index = {}
        else:
            self.document_index = {}
    
    def _save_document_index(self):
        """Save document index to JSON file"""
        index_file = self.vector_db_path / "document_index.json"
        try:
            with open(index_file, 'w', encoding='utf-8') as f:
                json.dump(self.document_index, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving document index: {e}")
    
    def _get_file_hash(self, file_path: Path) -> str:
        """Get hash of file content for change detection"""
        try:
            with open(file_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except Exception:
            return ""
    
    def _extract_text_from_pdf(self, file_path: Path) -> str:
        """Extract text from PDF file"""
        try:
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            return text
        except Exception as e:
            print(f"Error extracting text from PDF {file_path}: {e}")
            return ""
    
    def _extract_text_from_docx(self, file_path: Path) -> str:
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            print(f"Error extracting text from DOCX {file_path}: {e}")
            return ""
    
    def _extract_text_from_txt(self, file_path: Path) -> str:
        """Extract text from TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            print(f"Error extracting text from TXT {file_path}: {e}")
            return ""
    
    def _extract_text_from_file(self, file_path: Path) -> str:
        """Extract text from various file types"""
        file_extension = file_path.suffix.lower()
        
        if file_extension == '.pdf':
            return self._extract_text_from_pdf(file_path)
        elif file_extension == '.docx':
            return self._extract_text_from_docx(file_path)
        elif file_extension in ['.txt', '.md']:
            return self._extract_text_from_txt(file_path)
        else:
            print(f"Unsupported file type: {file_extension}")
            return ""
    
    def _split_text(self, text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
        """Split text into chunks for processing"""
        if not text.strip():
            return []
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        return text_splitter.split_text(text)
    
    def process_documents(self, force_reprocess: bool = False) -> Dict[str, int]:
        """Process all documents in the documents folder"""
        if not self.embeddings:
            print("Embeddings not initialized")
            return {}
        
        supported_extensions = {'.pdf', '.docx', '.txt', '.md'}
        processed_files = {}
        
        print(f"Scanning documents folder: {self.documents_folder}")
        
        for file_path in self.documents_folder.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                file_hash = self._get_file_hash(file_path)
                file_info = {
                    'hash': file_hash,
                    'size': file_path.stat().st_size,
                    'modified': datetime.fromtimestamp(file_path.stat().st_mtime).isoformat(),
                    'chunks': 0
                }
                
                # Check if file needs processing
                needs_processing = (
                    file_path.name not in self.document_index or
                    self.document_index[file_path.name]['hash'] != file_hash or
                    force_reprocess
                )
                
                if needs_processing:
                    print(f"Processing: {file_path.name}")
                    text = self._extract_text_from_file(file_path)
                    
                    if text.strip():
                        chunks = self._split_text(text)
                        file_info['chunks'] = len(chunks)
                        
                        # Add to vector store
                        if chunks:
                            if self.vector_store is None:
                                # Create new vector store
                                self.vector_store = FAISS.from_texts(
                                    chunks,
                                    self.embeddings
                                )
                            else:
                                # Add to existing vector store
                                self.vector_store.add_texts(chunks)
                            
                            self.document_index[file_path.name] = file_info
                            processed_files[file_path.name] = len(chunks)
                            print(f"Added {len(chunks)} chunks from {file_path.name}")
                        else:
                            print(f"No text extracted from {file_path.name}")
                    else:
                        print(f"No text content in {file_path.name}")
                else:
                    print(f"Skipping {file_path.name} (no changes)")
        
        # Save vector store and document index
        if processed_files:
            try:
                self.vector_store.save_local(str(self.vector_db_path))
                self._save_document_index()
                print(f"Saved vector database with {len(self.document_index)} documents")
            except Exception as e:
                print(f"Error saving vector database: {e}")
        
        return processed_files
    
    def search_documents(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search documents for relevant content"""
        if not self.vector_store:
            print("No vector database available")
            return []
        
        try:
            # Search for similar documents
            docs_and_scores = self.vector_store.similarity_search_with_score(query, k=top_k)
            
            results = []
            for doc, score in docs_and_scores:
                results.append({
                    'content': doc.page_content,
                    'score': float(score),
                    'source': 'document'
                })
            
            return results
        except Exception as e:
            print(f"Error searching documents: {e}")
            return []
    
    def get_document_info(self) -> Dict:
        """Get information about processed documents"""
        return {
            'total_documents': len(self.document_index),
            'documents': self.document_index,
            'vector_db_exists': self.vector_store is not None
        }
    
    def clear_database(self):
        """Clear the entire vector database"""
        try:
            # Remove vector database files
            for file_path in self.vector_db_path.iterdir():
                file_path.unlink()
            
            # Reset variables
            self.vector_store = None
            self.document_index = {}
            
            print("Vector database cleared")
        except Exception as e:
            print(f"Error clearing database: {e}")

def main():
    """Test the RAG system"""
    print("Jarvis RAG System")
    print("=" * 50)
    
    rag = RAGSystem()
    
    while True:
        print("\nOptions:")
        print("1. Process documents")
        print("2. Search documents")
        print("3. Show document info")
        print("4. Clear database")
        print("5. Exit")
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == "1":
            force = input("Force reprocess all documents? (y/n): ").lower() == 'y'
            results = rag.process_documents(force_reprocess=force)
            if results:
                print(f"\nProcessed {len(results)} documents:")
                for doc, chunks in results.items():
                    print(f"  - {doc}: {chunks} chunks")
            else:
                print("No documents processed")
        
        elif choice == "2":
            query = input("Enter search query: ").strip()
            if query:
                results = rag.search_documents(query)
                if results:
                    print(f"\nFound {len(results)} relevant results:")
                    for i, result in enumerate(results, 1):
                        print(f"\n{i}. Score: {result['score']:.3f}")
                        print(f"Content: {result['content'][:200]}...")
                else:
                    print("No relevant results found")
        
        elif choice == "3":
            info = rag.get_document_info()
            print(f"\nDocument Information:")
            print(f"Total documents: {info['total_documents']}")
            print(f"Vector DB exists: {info['vector_db_exists']}")
            if info['documents']:
                print("\nDocuments:")
                for doc, details in info['documents'].items():
                    print(f"  - {doc}: {details['chunks']} chunks")
        
        elif choice == "4":
            confirm = input("Are you sure you want to clear the database? (yes/no): ").lower()
            if confirm == "yes":
                rag.clear_database()
        
        elif choice == "5":
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice!")

if __name__ == "__main__":
    main() 