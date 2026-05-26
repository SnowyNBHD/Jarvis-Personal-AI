import argparse
import os
import json
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from peft import get_peft_model, LoraConfig, TaskType
import torch
from datasets import Dataset

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# Built-in training data - Clean format without any explanatory notes

training_data = []

def create_dataset_from_data(data):
    """Convert the training data into a format suitable for training"""
    formatted_data = []
    for item in data:
        # Create a clean conversation format without any extra formatting
        conversation = f"User: {item['instruction']}\nJarvis: {item['response']}"
        formatted_data.append({"text": conversation})
    
    return Dataset.from_list(formatted_data)

def tokenize_and_format_data(dataset, tokenizer, max_length):
    """Tokenize and format data for causal language modeling"""
    def tokenize_function(examples):
        # Tokenize the text
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            padding=False,
            max_length=max_length,
            return_tensors=None  # Return lists, not tensors
        )
        
        # For causal LM, we use the same input_ids as labels
        tokenized["labels"] = tokenized["input_ids"].copy()
        
        return tokenized
    
    # Apply tokenization
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )
    
    return tokenized_dataset

def main():
    parser = argparse.ArgumentParser(description="Fine-tune model with LoRA.")
    
    # Output and model settings
    parser.add_argument('--output_dir', type=str, default="lora_output", help='Output directory for trained model')
    
    # LoRA configuration
    parser.add_argument('--lora_r', type=int, default=8, help='LoRA rank (higher = more parameters, default: 8)')
    parser.add_argument('--lora_alpha', type=int, default=16, help='LoRA alpha (scaling factor, default: 16)')
    parser.add_argument('--lora_dropout', type=float, default=0.05, help='LoRA dropout rate (default: 0.05)')
    parser.add_argument('--target_modules', type=str, nargs='+', default=["q_proj", "v_proj"], 
                       help='Target modules for LoRA (default: ["q_proj", "v_proj"])')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=3, help='Number of training epochs (default: 3)')
    parser.add_argument('--batch_size', type=int, default=1, help='Training batch size (default: 1)')
    parser.add_argument('--learning_rate', type=float, default=2e-4, help='Learning rate (default: 2e-4)')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay (default: 0.01)')
    parser.add_argument('--warmup_steps', type=int, default=10, help='Warmup steps (default: 10)')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help='Gradient accumulation steps (default: 4)')
    parser.add_argument('--max_length', type=int, default=512, help='Maximum sequence length (default: 512)')
    parser.add_argument('--save_steps', type=int, default=50, help='Save checkpoint every N steps (default: 50)')
    parser.add_argument('--logging_steps', type=int, default=10, help='Log every N steps (default: 10)')
    parser.add_argument('--save_total_limit', type=int, default=2, help='Maximum number of checkpoints to save (default: 2)')
    
    # Advanced training options
    parser.add_argument('--fp16', action='store_true', help='Use FP16 precision (default: auto-detect)')
    parser.add_argument('--bf16', action='store_true', help='Use BF16 precision')
    parser.add_argument('--gradient_checkpointing', action='store_true', help='Enable gradient checkpointing to save memory')
    parser.add_argument('--dataloader_pin_memory', action='store_true', help='Pin memory in dataloader')
    
    args = parser.parse_args()

    # Print training configuration
    print("=" * 50)
    print("TRAINING CONFIGURATION")
    print("=" * 50)
    print(f"Output Directory: {args.output_dir}")
    print(f"LoRA Rank (r): {args.lora_r}")
    print(f"LoRA Alpha: {args.lora_alpha}")
    print(f"LoRA Dropout: {args.lora_dropout}")
    print(f"Target Modules: {args.target_modules}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Max Length: {args.max_length}")
    print(f"Gradient Accumulation Steps: {args.gradient_accumulation_steps}")
    print(f"Warmup Steps: {args.warmup_steps}")
    print(f"Training Examples: {len(training_data)}")
    print("=" * 50)

    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)

    # Set pad token if not already set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Setting up LoRA configuration...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    model = get_peft_model(model, lora_config)

    print("Creating training dataset...")
    train_dataset = create_dataset_from_data(training_data)
    
    print("Tokenizing and formatting dataset...")
    tokenized_dataset = tokenize_and_format_data(train_dataset, tokenizer, args.max_length)

    print("Setting up training arguments...")
    
    # Determine precision
    fp16 = args.fp16 or (torch.cuda.is_available() and not args.bf16)
    bf16 = args.bf16
    
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        fp16=fp16,
        bf16=bf16,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_checkpointing=args.gradient_checkpointing,
        dataloader_pin_memory=args.dataloader_pin_memory,
        remove_unused_columns=False,
        report_to=None,  # Disable wandb/tensorboard logging
    )

    print("Starting training...")
    
    # Custom data collator to handle padding properly
    def custom_data_collator(features):
        # Separate input_ids and labels
        input_ids = [feature["input_ids"] for feature in features]
        labels = [feature["labels"] for feature in features]
        
        # Pad both input_ids and labels to the same length
        max_length = max(len(ids) for ids in input_ids)
        
        # Pad input_ids
        padded_input_ids = []
        for ids in input_ids:
            padded = ids + [tokenizer.pad_token_id] * (max_length - len(ids))
            padded_input_ids.append(padded)
        
        # Pad labels (use -100 for padding tokens in labels)
        padded_labels = []
        for label_ids in labels:
            padded = label_ids + [-100] * (max_length - len(label_ids))
            padded_labels.append(padded)
        
        # Convert to tensors
        batch = {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }
        
        return batch
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=custom_data_collator,
    )
    
    trainer.train()
    
    print(f"Saving LoRA model to {args.output_dir}...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    print(f"Training complete! LoRA fine-tuned model saved to {args.output_dir}")

if __name__ == "__main__":
    main() 