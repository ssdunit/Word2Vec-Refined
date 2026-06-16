import torch 
from torch.utils.data import Dataset
from collections import Counter
import random
from datasets import load_dataset

def build_vocabulary(vocab_size=30000):
    print("Downloading text8 from hugging face")
    dataset = load_dataset("afmck/text8")
    text = dataset['train']['text'][0]

    words = text.split()
    words_count = Counter(words)
    top_words = words_count.most_common(vocab_size)

    w_to_idx = {word: i for i,(word,count) in enumerate(top_words)}
    idx_to_w = {i: word for word, i in w_to_idx.items()}
    data = [w_to_idx[word] for word in words if word in w_to_idx]
    return data,w_to_idx,idx_to_w

class SkipGramDataset(Dataset):
    def __init__(self,data,max_window_size = 5):
        self.data = data
        self.max_window_size = max_window_size

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        target_word = self.data[index]

        R = random.randint(1,self.max_window_size)
        start_index = max(0,index-R)
        end_index = min(len(self.data),index+R+1)

        context_words = self.data[start_index:index] + self.data[index + 1:end_index]
        
        if context_words:
            context_word = random.choice(context_words)
        else:
            context_word = target_word 
            
        return torch.tensor(target_word, dtype=torch.long), torch.tensor(context_word, dtype=torch.long)