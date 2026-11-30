import torch
import torch.nn.functional as F

def test_semantic_analogy(word_a, word_b, word_c, model, w2i, i2w, device, top_k=3):
    """
    Solves word analogies of the form: A is to B as C is to ? (e.g. king -> man | queen -> ?)
    Supports both standard Skip-gram and Skip-gram with Negative Sampling (SGNS).
    """
    model.eval()  # Set model to evaluation mode
    
    # 1. Quick vocabulary check
    for word in [word_a, word_b, word_c]:
        if word not in w2i:
            print(f"  [!] Word '{word}' is not in the vocabulary.")
            return

    # 2. Extract embedding weights (Robust fallback for both old and new model architectures)
    if hasattr(model, 'target_embeddings'):
        embeddings = model.target_embeddings.weight.data.to(device)
    elif hasattr(model, 'embeddings'):
        embeddings = model.embeddings.weight.data.to(device)
    else:
        print("  [!] Error: Model does not have recognized embedding weights.")
        return

    # 3. Retrieve vectors for our input words
    vec_a = embeddings[w2i[word_a]]
    vec_b = embeddings[w2i[word_b]]
    vec_c = embeddings[w2i[word_c]]

    # 4. Perform the Word2Vec Vector Math: Target = B - A + C
    target_vec = (vec_b - vec_a + vec_c).unsqueeze(0)

    # 5. Compute Cosine Similarities against all vocabulary vectors
    similarities = F.cosine_similarity(target_vec, embeddings, dim=1)
    
    # 6. Sort to find the highest matches
    sorted_indices = torch.argsort(similarities, descending=True)

    print(f"\nAnalogy: {word_a} -> {word_b} | {word_c} -> ?")
    
    count = 0
    for idx in sorted_indices:
        word = i2w[idx.item()]
        
        # We don't want to return the input words as the answer
        if word not in [word_a, word_b, word_c]:
            print(f"  {count + 1}. {word} (Similarity: {similarities[idx.item()].item():.4f})")
            count += 1
            if count == top_k:
                break