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

dataset_choice = input("Choose Dataset preference 1.Wiki-103, 2.Text8 : ").strip()

#Preparing data
print("Preparing Data")
data,w2i,i2w = build_vocabulary(dataset_choice,VOCAB_SIZE,threshold=THRESHOLD)
dataset = SkipGramDataset(data,max_window_size=5)
dataloader = DataLoader(dataset,batch_size=BATCH_SIZE,shuffle=True)
print("Initialising Skip-gram model")

#Initialize Model
model = SkipGram(VOCAB_SIZE,EMBED_DIM)
model = model.to(device)

TRAINING_LOG = "results/training_log.txt"
overwrite = True
if os.path.isfile(TRAINING_LOG):
    training_log_choice = input("Do you want to overwrite the existing training log? (Y/N): ").strip().lower()
    if(training_log_choice=="y"):
        with open("results/training_log.txt", "w") as log_file:
            log_file.write("Word2Vec SGNS Training Log \n")
            log_file.write(f"Vocab Size: {VOCAB_SIZE} | Embed Dim: {EMBED_DIM} | Batch: {BATCH_SIZE}\n")
            overwrite = True
    elif(training_log_choice=="n"):
        overwrite = False
    else:
        print("Wrong choice automatically overwriting ")
        with open("results/training_log.txt", "w") as log_file:
            log_file.write("Word2Vec SGNS Training Log \n")
            log_file.write(f"Vocab Size: {VOCAB_SIZE} | Embed Dim: {EMBED_DIM} | Batch: {BATCH_SIZE}\n")
            overwrite = True
else:
    with open("results/training_log.txt", "w") as log_file:
        log_file.write("Word2Vec SGNS Training Log \n")
        log_file.write(f"Vocab Size: {VOCAB_SIZE} | Embed Dim: {EMBED_DIM} | Batch: {BATCH_SIZE}\n")
        overwrite = True
      
QUESTION = input("Do you want to load your own model or DEFAULT MODEL(1/2): ")
if(QUESTION=="1"):
    LOAD_MODEL_PATH = input("Enter file name: ")
    MODEL_PATH= f"Saved_Models/{LOAD_MODEL_PATH}"
else:
    MODEL_PATH = "Saved_Models/FINAL_MODEL.pt"

def Load_model(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH,map_location=device,weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
     
if os.path.exists(MODEL_PATH):
    choice = input("Enter T for training U for use: ").strip().lower()
    if(choice=="u"):
        print("Found trained model\n")
        Load_model(MODEL_PATH)
        print("ANALOGY FINDER:\n")
        while True:
            word_a = input("Enter word_a(write quit to quit): ").strip().lower()
            if(word_a=="quit"): break
            word_b = input("Enter word_b: ").strip().lower()
            word_c = input("Enter word_c: ").strip().lower()
            test_semantic_analogy(word_a, word_b, word_c, model, w2i, i2w, device)
        sys.quit(0)
    elif(choice=="t"):
        print("Choose to train ALL THE BEST TO YOUR GPU OR CPU GNG:)")
    else:
        print("Wrong choice automatically choosing to train")


#TRAINING MODEL
print("Training model")
trained_model = TrainSkipGram(model=model,dataloader=dataloader,vocab_size=VOCAB_SIZE,embed_size=EMBED_DIM,w2i=w2i,i2w=i2w,device=device,epochs=EPOCHS,overwrite=overwrite)
print("Training complete!")

final_checkpoint = {
    'embed_dim':EMBED_DIM,
    'vocab_size':VOCAB_SIZE,
    'w2i':w2i,
    'i2w':i2w,
    'model_state_dict':trained_model.state_dict()
}

os.makedirs("Saved_Models",exist_ok=True)

QUESTION = input("Do you want to save your own model name or DEFAULT MODEL name(1/2): ")
if(QUESTION=="1"):
    LOAD_MODEL_PATH = input("Enter file name: ")
    SAVED_MODEL = f"Saved_Models/{LOAD_MODEL_PATH}"
else:
    SAVED_MODEL = "Saved_Models/FINAL_MODEL.pt"

if os.path.isfile(SAVED_MODEL):
    overwrite_model = input("SAVED MODEL FOUND! Do you want to overwrite it or do you want to save it by other name?(1/2): ").strip().lower()
    if(overwrite_model=="1"):
        torch.save(final_checkpoint,SAVED_MODEL)
    elif overwrite_model=="2":
        NEW_NAME_MODEL = input("Enter the name of your trained model: ")
        SAVED_MODEL = NEW_NAME_MODEL
        torch.save(final_checkpoint,SAVED_MODEL)

torch.save(final_checkpoint,SAVED_MODEL)
print("Saved model successfully")

print("Do you want to test it?")
choicee = input("Enter Y/N: ").strip().lower()
if(choicee=="y"):
    print("\nANALOGY FINDER: ")
    Load_model(SAVED_MODEL)
    while True:
            word_a = input("Enter word_a (Enter quit to quit): ").strip().lower()
            word_b = input("Enter word_b: ").strip().lower()
            word_c = input("Enter word_c: ").strip().lower()
            if(word_a=='quit'):
                sys.quit(0)
            test_semantic_analogy(word_a, word_b, word_c, model, w2i, i2w,device)