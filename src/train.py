import torch.nn as nn
import torch.nn.functional as f
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import torch
import time

#model
class SkipGram(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super(SkipGram,self).__init__()
        #Projection layer
        self.target_embeddings = nn.Embedding(vocab_size,embed_dim)
        self.context_embeddings = nn.Embedding(vocab_size,embed_dim)
        init_range = 0.5/embed_dim
        self.target_embeddings.weight.data.uniform_(-init_range,init_range)
        self.context_embeddings.weight.data.uniform_(0,0)

    def forward(self,target,context,negative_words):
        v_target = self.target_embeddings(target)
        v_context = self.context_embeddings(context)
        v_neg = self.context_embeddings(negative_words)
        pos_sum = torch.sum(v_target*v_context,dim=1)
        pos_loss = -f.logsigmoid(pos_sum)
        neg_sum = torch.bmm(v_neg,v_target.unsqueeze(2)).squeeze(2)
        neg_loss = -torch.sum(f.logsigmoid(-neg_sum),dim=1)
        #embeds = self.embeddings(target_word)
        #out = self.linear(embeds)
        return (pos_loss+neg_loss).mean()
    
def TrainSkipGram(model,dataloader,device,vocab_size,embed_size,w2i,i2w,epochs=3,num_neg_samples =5,overwrite=False):
    #losss = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(),lr=0.001)
    #scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    model.train()
    for epoch in range(epochs):
        start_time = time.time()
        total_loss=0
        progress_bar = tqdm(dataloader,desc=f"Epoch {epoch+1}/{epochs}",mininterval=2.0)
        for target,context in progress_bar:
            target,context = target.to(device),context.to(device)
            batch_size = target.size(0)
            negative_words = torch.randint(0,vocab_size,(batch_size,num_neg_samples)).to(device)
            optimizer.zero_grad()
           # log_probs = model(target)
            loss = model(target,context,negative_words)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            progress_bar.set_postfix({"Loss":f"{loss.item():.4f}"})
        #scheduler.step()
        end_time = time.time()
        elapsed_time = end_time-start_time
        hrs,rem = divmod(elapsed_time,3600)
        mins,secs = divmod(rem,60)
        print(f"Epoch {epoch+1}/{epochs}|Loss: {total_loss/len(dataloader):.4f}")
        checkpoint_path = f"checkpoints/model_epoch{epoch+1}.pt"
        torch.save({'epoch':epoch+1,'embed_dim':embed_size,'vocab_size':vocab_size,'w2i':w2i,'i2w':i2w,'model_state_dict':model.state_dict()},checkpoint_path)
        #current_lr = scheduler.get_last_lr()[0]
        epoch_summary = f"End of Epoch {epoch+1}/{epochs} | Average Loss: {total_loss / len(dataloader):.4f} | Time: {int(hrs)}h {int(mins)}m {int(secs)}s"
        print(f"\n{epoch_summary}")
        log_mode = "a" if (overwrite and epoch==0) else "a"
        with open("results/training_log.txt", log_mode) as log_file:
            log_file.write(epoch_summary + "\n")
    return model
        