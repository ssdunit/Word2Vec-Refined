import torch 
from torch.utils.data import DataLoader

from data import build_vocabulary,SkipGramDataset
from train import SkipGram,TrainSkipGram
from evaluate import test_semantic_analogy

import os
import sys

#FILE_PATH = "src/text8.txt"
VOCAB_SIZE = 30000
EMBED_DIM = 300
BATCH_SIZE = 2048
EPOCHS = 3
THRESHOLD = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

os.makedirs("results",exist_ok=True)
os.makedirs("checkpoints",exist_ok=True)
#Preparing data
print("Preparing Data")
data,w2i,i2w = build_vocabulary(VOCAB_SIZE,threshold=THRESHOLD)
dataset = SkipGramDataset(data,max_window_size=5)
dataloader = DataLoader(dataset,batch_size=BATCH_SIZE,shuffle=True)
print("Initialising Skip-gram model")
#Initialize Model
model = SkipGram(VOCAB_SIZE,EMBED_DIM)
model = model.to(device)
print("Training model")
with open("results/training_log.txt", "w") as log_file:
        log_file.write("Word2Vec SGNS Training Log \n")
        log_file.write(f"Vocab Size: {VOCAB_SIZE} | Embed Dim: {EMBED_DIM} | Batch: {BATCH_SIZE}\n")

MODEL_PATH = "FINAL_MODEL.pt"
def Load_model(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH,map_location=device,weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
     

if os.path.exists(MODEL_PATH):
    choice = input("Enter T for training U for use")
    choice.strip().lower()
    if(choice=='u'):
        print("Found trained model\n")
        Load_model(MODEL_PATH)
        print("ANALOGY FINDER:\n")
        while True:
            word_a = input("Enter word_a(write quit to quit): ")
            if(word_a=="quit"): break
            word_b = input("Enter word_b: ")
            word_c = input("Enter word_c: ")
            word_a.strip().lower()
            word_b.strip().lower()
            word_c.strip().lower()
            test_semantic_analogy(word_a, word_b, word_c, model, w2i, i2w, device)
        sys.quit(0)
    elif(choice=='t'):
        print("Choose to train ALL THE BEST TO YOUR GPU OR CPU GNG:)")
    else:
        print("Wrong choice automatically choosing to train")


#TRAINING MODEL
trained_model = TrainSkipGram(model=model,dataloader=dataloader,vocab_size=VOCAB_SIZE,embed_size=EMBED_DIM,w2i=w2i,i2w=i2w,device=device,epochs=EPOCHS)
print("Training complete!")
final_checkpoint = {
    'embed_dim':EMBED_DIM,
    'vocab_size':VOCAB_SIZE,
    'w2i':w2i,
    'i2w':i2w,
    'model_state_dict':trained_model.state_dict()
}
torch.save(final_checkpoint,"FINAL_MODEL.pt")
print("Saved model successfully")
print("Do you want to test it?")
choicee = input("Enter Y/N:")
choicee.strip().lower()
if(choicee=='y'):
    print("\nANALOGY FINDER: ")
    Load_model(MODEL_PATH)
    while True:
            word_a = input("Enter word_a (Enter quit to quit): ")
            word_b = input("Enter word_b: ")
            word_c = input("Enter word_c: ")
            word_a.strip().lower()
            word_b.strip().lower()
            word_c.strip().lower()
            if(word_a=='quit'):
                break
            test_semantic_analogy(word_a, word_b, word_c, model, w2i, i2w,device)