import os
import sys
import torch
import json
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer
import re
from datetime import datetime
import subprocess


# Set up project root and config/models directories
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(PROJECT_ROOT, 'config')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

# Try to import BitsAndBytesConfig, but handle if it's not available
try:
    from transformers import BitsAndBytesConfig
    BITSANDBYTES_AVAILABLE = True
except (ImportError, AttributeError) as e:
    BITSANDBYTES_AVAILABLE = False
    print(f"Warning: bitsandbytes not available ({e}). Quantization will be skipped.")

# Import RAG system
from .rag_system import RAGSystem

SYSTEM_PROMPT_FILE = os.path.join(CONFIG_DIR, 'system_prompt.txt')
MEMORY_FILE = os.path.join(CONFIG_DIR, 'long_term_memory.json')

# Simple short-term memory list
short_term_memory = []

# Patterns to extract facts to remember
REMEMBER_PATTERNS = [
    re.compile(r"remember that (.+)", re.IGNORECASE),
    re.compile(r"my name is ([\w ]+)", re.IGNORECASE),
    re.compile(r"i am ([\w ]+)", re.IGNORECASE),
    re.compile(r"i'm ([\w ]+)", re.IGNORECASE),
    re.compile(r"i like (.+)", re.IGNORECASE),
    re.compile(r"i love (.+)", re.IGNORECASE),
    re.compile(r"i hate (.+)", re.IGNORECASE),
    re.compile(r"i work as (.+)", re.IGNORECASE),
    re.compile(r"i work at (.+)", re.IGNORECASE),
    re.compile(r"i live in (.+)", re.IGNORECASE),
    re.compile(r"my favorite (.+) is (.+)", re.IGNORECASE),
    re.compile(r"i prefer (.+)", re.IGNORECASE),
]

def load_system_prompt():
    if os.path.exists(SYSTEM_PROMPT_FILE):
        with open(SYSTEM_PROMPT_FILE, 'r', encoding='utf-8') as f:
            return f.read().strip()
    return "You are Jarvis, a helpful AI assistant."

def load_long_term_memory():
    """Load long-term memory from JSON file"""
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
                memory = json.load(f)
                print(f"Loaded {len(memory.get('facts', []))} long-term memories")
                return memory
        except (json.JSONDecodeError, FileNotFoundError):
            print("Creating new long-term memory file")
    
    # Initialize with default structure
    return {
        "user_info": {},
        "facts": [],
        "preferences": {},
        "last_updated": datetime.now().isoformat()
    }

def save_long_term_memory(memory):
    """Save long-term memory to JSON file"""
    memory["last_updated"] = datetime.now().isoformat()
    try:
        with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(memory, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(memory.get('facts', []))} memories to long-term storage")
    except Exception as e:
        print(f"Error saving memory: {e}")

def extract_memory(user_input):
    """Extract facts from user input for both short and long term memory"""
    facts = []
    for pattern in REMEMBER_PATTERNS:
        match = pattern.search(user_input)
        if match:
            fact = match.group(0).capitalize()
            facts.append(fact)
    return facts

def add_to_long_term_memory(memory, user_input):
    """Add new information to long-term memory"""
    facts = extract_memory(user_input)
    if facts:
        for fact in facts:
            if fact not in memory["facts"]:
                memory["facts"].append(fact)
                print(f"Added to long-term memory: {fact}")
        save_long_term_memory(memory)
    return facts

def should_include_memory(user_input, memory):
    """Determine if memory context should be included"""
    user_input_lower = user_input.lower()
    
    # Keywords that suggest personal context might be relevant
    personal_keywords = [
        'my', 'me', 'i', 'myself', 'personal', 'preference', 'like', 'love', 'hate',
        'favorite', 'remember', 'remind', 'about me', 'my name', 'i am', "i'm",
        'what do you know', 'tell me about', 'do you remember'
    ]
    
    # Check if the input contains personal keywords
    if any(keyword in user_input_lower for keyword in personal_keywords):
        return True
    
    # Check if any memory facts are mentioned in the input
    for fact in memory["facts"]:
        fact_words = fact.lower().split()
        if any(word in user_input_lower for word in fact_words if len(word) > 3):  # Only check words longer than 3 chars
            return True
    
    # Check if any user info is mentioned
    for key, value in memory["user_info"].items():
        if key.lower() in user_input_lower or value.lower() in user_input_lower:
            return True
    
    # Check if any preferences are mentioned
    for key, value in memory["preferences"].items():
        if key.lower() in user_input_lower or value.lower() in user_input_lower:
            return True
    
    return False

def build_memory_context(memory, short_term_memory, user_input):
    """Build context from both short and long term memory, but only include relevant information"""
    context_parts = []
    
    # Only include memories that are relevant to the current conversation
    user_input_lower = user_input.lower()
    
    # Add relevant long-term memories
    relevant_facts = []
    for fact in memory["facts"]:
        fact_lower = fact.lower()
        # Check if the fact is relevant to the current conversation
        if any(word in user_input_lower for word in fact_lower.split() if len(word) > 3):
            relevant_facts.append(fact)
    
    if relevant_facts:
        context_parts.append("Relevant memories:")
        for fact in relevant_facts:
            context_parts.append(f"- {fact}")
    
    # Add user info only if relevant
    if memory["user_info"]:
        relevant_info = {}
        for key, value in memory["user_info"].items():
            if key.lower() in user_input_lower or value.lower() in user_input_lower:
                relevant_info[key] = value
        
        if relevant_info:
            context_parts.append("Relevant user information:")
            for key, value in relevant_info.items():
                context_parts.append(f"- {key}: {value}")
    
    # Add preferences only if relevant
    if memory["preferences"]:
        relevant_prefs = {}
        for key, value in memory["preferences"].items():
            if key.lower() in user_input_lower or value.lower() in user_input_lower:
                relevant_prefs[key] = value
        
        if relevant_prefs:
            context_parts.append("Relevant preferences:")
            for key, value in relevant_prefs.items():
                context_parts.append(f"- {key}: {value}")
    
    # Add short-term memory (always include recent context)
    if short_term_memory:
        context_parts.append("Recent context:")
        for fact in short_term_memory[-3:]:  # Only last 3 recent memories
            context_parts.append(f"- {fact}")
    
    return "\n".join(context_parts) if context_parts else ""

def should_use_rag(user_input):
    """Determine if RAG should be used for this query"""
    user_input_lower = user_input.lower()
    
    # Keywords that suggest document-based questions
    rag_keywords = [
        'document', 'file', 'pdf', 'report', 'manual', 'guide', 'tutorial',
        'what does it say', 'what is written', 'according to', 'in the document',
        'read', 'find', 'search', 'look up', 'reference', 'based on the document'
    ]
    
    # Check if the input contains RAG-related keywords
    if any(keyword in user_input_lower for keyword in rag_keywords):
        return True
    
    # Check if it's a question that might benefit from document knowledge
    question_words = ['what', 'how', 'why', 'when', 'where', 'which', 'who']
    if any(word in user_input_lower.split() for word in question_words):
        return True
    
    return False

def load_model():
    """Load the base model"""
    print("Loading base model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODELS_DIR)
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Try different loading strategies - 4-bit is fastest and most memory efficient
    base_model = None
    loading_strategies = []
    
    # Only add quantization strategies if bitsandbytes is available
    if BITSANDBYTES_AVAILABLE:
        loading_strategies.extend([
            {
                "name": "4-bit quantization",
                "config": {
                    "quantization_config": BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                    ),
                    "device_map": "auto",
                    "torch_dtype": torch.float16,
                    "trust_remote_code": True
                }
            },
            {
                "name": "8-bit quantization",
                "config": {
                    "quantization_config": BitsAndBytesConfig(
                        load_in_8bit=True,
                        bnb_8bit_compute_dtype=torch.float16,
                    ),
                    "device_map": "auto",
                    "torch_dtype": torch.float16,
                    "trust_remote_code": True
                }
            }
        ])
    
    # Always add full precision as fallback
    loading_strategies.append({
        "name": "no quantization (full precision)",
        "config": {
            "device_map": "auto",
            "torch_dtype": torch.float16,
            "trust_remote_code": True
        }
    })
    
    for strategy in loading_strategies:
        try:
            print(f"Trying {strategy['name']}...")
            base_model = AutoModelForCausalLM.from_pretrained(
                MODELS_DIR,
                **strategy['config']
            )
            print(f"Successfully loaded model using {strategy['name']}")
            break
        except Exception as e:
            print(f"Failed to load with {strategy['name']}: {str(e)}")
            if strategy == loading_strategies[-1]:  # Last strategy
                print("All loading strategies failed!")
                raise e
            continue
    
    if base_model is None:
        raise RuntimeError("Failed to load the base model with any strategy")
    
    return tokenizer, base_model

def main():
    try:
        # Load model and tokenizer
        print("Starting Jarvis initialization...")
        tokenizer, model = load_model()
        
        system_prompt = load_system_prompt()
        
        # Load long-term memory
        long_term_memory = load_long_term_memory()
        
        # Initialize RAG system
        print("Initializing RAG system...")
        try:
            rag_system = RAGSystem()
            print("RAG system initialized successfully")
        except Exception as e:
            print(f"Error initializing RAG system: {e}")
            print("RAG functionality will be disabled")
            rag_system = None
            
    except Exception as e:
        print(f"Critical error during initialization: {e}")
        print("Please check your model files and try again.")
        return
    
    # Clear GPU memory if available
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    
    print("Jarvis is ready! Type 'exit' to quit.")
    print("Commands: 'memory' to view memories, 'clear memory' to clear short-term memory")
    print("Commands: 'rag info' to view document info, 'rag process' to process documents")
    history = []
    global short_term_memory
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        
        # Handle special commands
        if user_input.lower() == "memory":
            print("\n=== LONG-TERM MEMORY ===")
            if long_term_memory["facts"]:
                print("Facts:")
                for i, fact in enumerate(long_term_memory["facts"], 1):
                    print(f"{i}. {fact}")
            if long_term_memory["user_info"]:
                print("\nUser Information:")
                for key, value in long_term_memory["user_info"].items():
                    print(f"- {key}: {value}")
            if long_term_memory["preferences"]:
                print("\nPreferences:")
                for key, value in long_term_memory["preferences"].items():
                    print(f"- {key}: {value}")
            print("=======================\n")
            continue
        
        if user_input.lower() == "clear memory":
            short_term_memory.clear()
            print("Short-term memory cleared.")
            continue
        
        # Volume control via nircmd.exe
        if user_input.lower() == "volume up":
            try:
                result = subprocess.run([".\\nircmd.exe", "changesysvolume", "10000"], capture_output=True, text=True, timeout=10)
                if result.returncode == 0:
                    print("Jarvis: Volume increased.")
                else:
                    print(f"Jarvis: Error increasing volume: {result.stderr.strip()}")
            except Exception as e:
                print(f"Jarvis: Exception running nircmd.exe: {e}")
            continue
        if user_input.lower() == "volume down":
            try:
                result = subprocess.run([".\\nircmd.exe", "changesysvolume", "-10000"], capture_output=True, text=True, timeout=10)
                if result.returncode == 0:
                    print("Jarvis: Volume decreased.")
                else:
                    print(f"Jarvis: Error decreasing volume: {result.stderr.strip()}")
            except Exception as e:
                print(f"Jarvis: Exception running nircmd.exe: {e}")
            continue
        
        # Spotify playback controls using spotify_control.py
                # Spotify playback controls removed for cleanup
        
        # RAG commands
        if user_input.lower() == "rag info":
            if rag_system:
                info = rag_system.get_document_info()
                print(f"\nRAG Document Information:")
                print(f"Total documents: {info['total_documents']}")
                print(f"Vector DB exists: {info['vector_db_exists']}")
                if info['documents']:
                    print("\nDocuments:")
                    for doc, details in info['documents'].items():
                        print(f"  - {doc}: {details['chunks']} chunks")
            else:
                print("RAG system not available")
            continue
        
        if user_input.lower() == "rag process":
            if rag_system:
                print("Processing documents...")
                results = rag_system.process_documents()
                if results:
                    print(f"Processed {len(results)} documents:")
                    for doc, chunks in results.items():
                        print(f"  - {doc}: {chunks} chunks")
                else:
                    print("No documents processed")
            else:
                print("RAG system not available")
            continue
        
        # Extract and store facts
        new_facts = add_to_long_term_memory(long_term_memory, user_input)
        if new_facts:
            short_term_memory.extend(new_facts)
        
        # Build memory context only if relevant
        memory_context = ""
        if should_include_memory(user_input, long_term_memory):
            memory_context = build_memory_context(long_term_memory, short_term_memory, user_input)
        
        # Get RAG context if needed
        rag_context = ""
        if rag_system and should_use_rag(user_input):
            try:
                rag_results = rag_system.search_documents(user_input, top_k=3)
                if rag_results:
                    rag_context = "Relevant document information:\n"
                    for i, result in enumerate(rag_results, 1):
                        rag_context += f"{i}. {result['content'][:300]}...\n"
                    print(f"Found {len(rag_results)} relevant document sections")
            except Exception as e:
                print(f"Error searching documents: {e}")
        
        # Build prompt
        prompt = system_prompt
        if memory_context:
            prompt += "\n\nRelevant Context:\n" + memory_context
        if rag_context:
            prompt += "\n\n" + rag_context
        prompt += "\n" + "\n".join(history + [f"User: {user_input}", "Jarvis:"])
        
        try:
            print("Processing your message...", flush=True)
            
            # Tokenize input
            inputs = tokenizer(prompt, return_tensors="pt", return_attention_mask=True)
            
            # Find the correct device for the model's input layer
            # When using device_map="auto", we need to find where the embedding layer is
            device = None
            if hasattr(model, 'get_input_embeddings'):
                try:
                    # Get the device of the input embeddings layer
                    embedding_layer = model.get_input_embeddings()
                    device = next(embedding_layer.parameters()).device
                except:
                    pass
            
            # Fallback: try to get device from model itself
            if device is None:
                if hasattr(model, 'device') and model.device.type != 'meta':
                    device = model.device
                elif hasattr(model, 'hf_device_map'):
                    # For device_map="auto", find the first non-meta device
                    for dev in model.hf_device_map.values():
                        if isinstance(dev, torch.device) and dev.type != 'meta':
                            device = dev
                            break
                    if device is None:
                        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                else:
                    # Try to get from model parameters
                    try:
                        device = next(model.parameters()).device
                        if device.type == 'meta':
                            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                    except:
                        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
            if device is None:
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
            print(f"Moving inputs to device: {device}", flush=True)
            
            # Move inputs to the correct device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            print("Generating response...", flush=True)
            
            # Get eos_token_id - handle both single value and list
            eos_token_id = tokenizer.eos_token_id
            if isinstance(eos_token_id, list) and len(eos_token_id) > 0:
                eos_token_id = eos_token_id[0]
            
            # Generate with inputs on the correct device
            with torch.no_grad():
                output = model.generate(
                    inputs['input_ids'],
                    attention_mask=inputs.get('attention_mask', None),
                    max_new_tokens=128,
                    min_new_tokens=1,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    eos_token_id=eos_token_id,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1
                )
            
            print("Decoding response...", flush=True)
            
            # Decode the new tokens only (skip the input tokens)
            input_length = inputs['input_ids'].shape[1]
            response = tokenizer.decode(output[0][input_length:], skip_special_tokens=True)
            
            # Clean up the response - remove any "Note:" statements and extra formatting
            response = response.strip()
            
            # Remove any "Note:" statements
            if "Note:" in response:
                response = response.split("Note:")[0].strip()
            
            # Only show Jarvis's reply up to the next 'User:'
            if "User:" in response:
                response = response.split("User:")[0].strip()
            
            # Remove any "Jarvis:" prefixes if they appear
            if response.startswith("Jarvis:"):
                response = response[7:].strip()
            
            # If response is empty, provide a default
            if not response:
                response = "I'm processing your request. Could you rephrase that?"
            
            print(f"Jarvis: {response}")
            
        except Exception as e:
            print(f"Error generating response: {e}")
            import traceback
            traceback.print_exc()
            response = "I encountered an error processing your request. Please try again."
            print(f"Jarvis: {response}")
        
        history.append(f"User: {user_input}")
        history.append(f"Jarvis: {response}")
        
        # Limit history to prevent it from growing too large
        if len(history) > 20:  # Keep last 10 exchanges
            history = history[-20:]

if __name__ == "__main__":
    main()