# docs/fine_tuning_loss_design.md - Loss Function Design and API Verification

We have inspected the installed `sentence-transformers` library (version `5.7.0`) and verified the implementation details of `MultipleNegativesRankingLoss`.

---

## 1. Chosen Loss Function
We will use **`MultipleNegativesRankingLoss` (MNRL)**.

---

## 2. API Verification & Compatibility
The source code check confirmed that `MultipleNegativesRankingLoss` computes embeddings for an arbitrary number of inputs:
`embeddings = [self.model(sentence_feature)["sentence_embedding"] for sentence_feature in sentence_features]`

It designates:
- `embeddings[0]` as **queries** (anchors).
- `embeddings[1:]` as **documents** (candidates).

When provided with a triplet list `[query, positive_passage, hard_negative_passage]` (length 3):
- `embeddings[0]` represents the query batch.
- `embeddings[1]` represents the positive passage batch.
- `embeddings[2]` represents the hard negative passage batch.

The loss concatenates `embeddings[1]` and `embeddings[2]` into `docs_all`. It then computes the similarity matrix between queries and `docs_all`.
The positive target is indexed from `embeddings[1]`, and all other items (positives from other queries, and the explicit hard negatives) serve as the contrastive negatives in the softmax denominator.

This maps **perfectly** and **correctly** to our training examples without requiring any API modifications or custom loss classes.

---

## 3. In-Batch Negatives and Hard Negatives
- **In-Batch Negatives**: For a query $q_i$, the positive passages $p_j$ (where $j \neq i$) and hard negatives $n_j$ of other queries in the same training batch act as negative candidates.
- **Explicit Hard Negatives**: The negative passage $n_i$ (extracted from `negative_passages` list where `is_selected == 0`) is explicitly added to the denominator, forcing the model to distinguish it from the positive passage $p_i$.

---

## 4. Hardware and VRAM Limitations
Because we are passing triplets `[query, positive, hard_negative]`, each training sample requires encoding **3 sentences**.
- For a physical batch size of `8`, the model will encode `24` sentences per forward pass.
- For a physical batch size of `16`, the model will encode `48` sentences per forward pass.
This is highly memory efficient and fits comfortably within the 6 GB VRAM constraint of the NVIDIA GeForce RTX 3050 Laptop GPU. We will set maximum sequence length to `128` to ensure safe headroom.
