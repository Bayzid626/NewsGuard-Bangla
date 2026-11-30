from transformers import AutoTokenizer

MODEL_NAME = "csebuetnlp/banglabert"

print("Loading BanglaBERT Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

text = "বাংলাদেশের সংবাদ যাচাই করা গুরুত্বপূর্ণ।"

tokens = tokenizer.tokenize(text)

print("Original Text:", text)
print("Tokens:", tokens)
print("Tokenizer loaded successfully!")