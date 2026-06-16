import torch.nn as nn
import torch.nn.functional as f
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import torch

#model
class SkipGram(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super(SkipGram,self).__init__()
        #Projection layer
        self.embeddings = nn.Embedding(vocab_size,embed_dim)
        #Log linear function
        self.linear = nn.Linear(embed_dim,vocab_size)

    def forward(self,target_word):
        embeds = self.embeddings(target_word)
        out = self.linear(embeds)
        return f.log_softmax(out, dim=1)
    
def TrainSkipGram(model,dataloader,device,vocab_size,embed_size,w2i,i2w,epochs=3):
    losss = nn.NLLLoss()
    optimizer = optim.Adagrad(model.parameters(),lr=0.025)
    model.train()
    for epoch in range(epochs):
        total_loss=0
        progress_bar = tqdm(dataloader,desc=f"Epoch {epoch+1}/{epochs}",mininterval=2.0)
        for target,context in progress_bar:
            target,context = target.to(device),context.to(device)
            optimizer.zero_grad()
            log_probs = model(target)
            loss = losss(log_probs,context)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            progress_bar.set_postfix({"Loss":f"{loss.item():.4f}"})

        print(f"Epoch {epoch+1}/{epochs}|Loss: {total_loss/len(dataloader):.4f}")
        checkpoint_path = f"checkpoints/model_epoch{epoch+1}.pt"
        torch.save({'epoch':epoch+1,'embed_dim':embed_size,'vocab_size':vocab_size,'w2i':w2i,'i2w':i2w,'model_state_dict':model.state_dict()},checkpoint_path)
    return model
        