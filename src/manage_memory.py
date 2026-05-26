#!/usr/bin/env python3
"""
Memory Management Script for Jarvis
Allows you to manually view, add, edit, and delete long-term memories
"""

import json
import os
from datetime import datetime

MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'long_term_memory.json')

def load_memory():
    """Load memory from JSON file"""
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            print("Creating new memory file...")
    
    return {
        "user_info": {},
        "facts": [],
        "preferences": {},
        "last_updated": datetime.now().isoformat()
    }

def save_memory(memory):
    """Save memory to JSON file"""
    memory["last_updated"] = datetime.now().isoformat()
    with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(memory, f, indent=2, ensure_ascii=False)
    print("Memory saved successfully!")

def display_memory(memory):
    """Display current memory contents"""
    print("\n" + "="*50)
    print("CURRENT LONG-TERM MEMORY")
    print("="*50)
    
    if memory["facts"]:
        print("\nFACTS:")
        for i, fact in enumerate(memory["facts"], 1):
            print(f"  {i}. {fact}")
    else:
        print("\nFACTS: None")
    
    if memory["user_info"]:
        print("\nUSER INFORMATION:")
        for key, value in memory["user_info"].items():
            print(f"  - {key}: {value}")
    else:
        print("\nUSER INFORMATION: None")
    
    if memory["preferences"]:
        print("\nPREFERENCES:")
        for key, value in memory["preferences"].items():
            print(f"  - {key}: {value}")
    else:
        print("\nPREFERENCES: None")
    
    print(f"\nLast updated: {memory['last_updated']}")
    print("="*50)

def add_fact(memory):
    """Add a new fact to memory"""
    fact = input("Enter the fact to remember: ").strip()
    if fact:
        if fact not in memory["facts"]:
            memory["facts"].append(fact)
            print(f"Added fact: {fact}")
        else:
            print("This fact already exists!")
    else:
        print("Fact cannot be empty!")

def remove_fact(memory):
    """Remove a fact from memory"""
    if not memory["facts"]:
        print("No facts to remove!")
        return
    
    print("\nCurrent facts:")
    for i, fact in enumerate(memory["facts"], 1):
        print(f"  {i}. {fact}")
    
    try:
        index = int(input("\nEnter the number of the fact to remove: ")) - 1
        if 0 <= index < len(memory["facts"]):
            removed = memory["facts"].pop(index)
            print(f"Removed: {removed}")
        else:
            print("Invalid number!")
    except ValueError:
        print("Please enter a valid number!")

def add_user_info(memory):
    """Add user information"""
    key = input("Enter the type of information (e.g., name, age, location): ").strip()
    value = input(f"Enter your {key}: ").strip()
    
    if key and value:
        memory["user_info"][key] = value
        print(f"Added {key}: {value}")
    else:
        print("Both key and value are required!")

def add_preference(memory):
    """Add a preference"""
    key = input("Enter the preference category (e.g., food, music, movies): ").strip()
    value = input(f"Enter your preference for {key}: ").strip()
    
    if key and value:
        memory["preferences"][key] = value
        print(f"Added preference: {key} = {value}")
    else:
        print("Both category and preference are required!")

def clear_memory(memory):
    """Clear all memory"""
    confirm = input("Are you sure you want to clear ALL memory? (yes/no): ").lower()
    if confirm == "yes":
        memory["facts"] = []
        memory["user_info"] = {}
        memory["preferences"] = {}
        print("All memory cleared!")
    else:
        print("Memory clear cancelled.")

def main():
    print("Jarvis Memory Manager")
    print("Manage your AI's long-term memory")
    
    memory = load_memory()
    
    while True:
        print("\n" + "-"*30)
        print("MEMORY MANAGEMENT MENU")
        print("-"*30)
        print("1. View current memory")
        print("2. Add a fact")
        print("3. Remove a fact")
        print("4. Add user information")
        print("5. Add preference")
        print("6. Clear all memory")
        print("7. Save and exit")
        print("8. Exit without saving")
        print("-"*30)
        
        choice = input("Enter your choice (1-8): ").strip()
        
        if choice == "1":
            display_memory(memory)
        elif choice == "2":
            add_fact(memory)
        elif choice == "3":
            remove_fact(memory)
        elif choice == "4":
            add_user_info(memory)
        elif choice == "5":
            add_preference(memory)
        elif choice == "6":
            clear_memory(memory)
        elif choice == "7":
            save_memory(memory)
            print("Goodbye!")
            break
        elif choice == "8":
            print("Exiting without saving changes...")
            break
        else:
            print("Invalid choice! Please enter 1-8.")

if __name__ == "__main__":
    main() 