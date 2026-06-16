import torch
import torch.nn.functional as F

def test_semantic_analogy(w_a, w_b, w_c, model, word_to_idx, idx_to_word, device):
    """
    Evaluates: w_a is to w_b as w_c is to X
    Example: Paris is to France as Rome is to X -> X should be Italy
    """
    model.eval()
    embeddings = model.embeddings.weight.data.to(device)
    
    for w in [w_a, w_b, w_c]:
        if w not in word_to_idx:
            return f"Error: '{w}' is not in the vocabulary."

    idx_a = word_to_idx[w_a]
    idx_b = word_to_idx[w_b]
    idx_c = word_to_idx[w_c]
    
    vec_a = embeddings[idx_a]
    vec_b = embeddings[idx_b]
    vec_c = embeddings[idx_c]
    
    # The core analogy operation: X = B - A + C
    target_vec = vec_b - vec_a + vec_c
    
    # Calculate cosine distance across the entire vocabulary
    similarities = F.cosine_similarity(target_vec.unsqueeze(0), embeddings)
    sorted_indices = torch.argsort(similarities, descending=True)
    
    # Discard the input words from the prediction results
    input_indices = {idx_a, idx_b, idx_c}
    
    print(f"Analogy: {w_a} -> {w_b} | {w_c} -> ?")
    
    results = []
    # Fetch the top 3 closest words
    for idx in sorted_indices:
        if idx.item() not in input_indices:
            word = idx_to_word[idx.item()]
            score = similarities[idx.item()].item()
            results.append((word, score))
            if len(results) == 3:
                break
                
    for i, (word, score) in enumerate(results):
        print(f"  {i+1}. {word} (Similarity: {score:.4f})")
        
    return results[0][0] # Return the top predicted word