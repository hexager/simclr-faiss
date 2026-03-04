# ArtExtract — Task 2: Painting Similarity Search
## Self-Supervised Contrastive Learning with SimCLR

**Dataset**: National Gallery of Art Open Data — 4,037 paintings  
**Model**: SimCLR (Chen et al. 2020) — self-supervised contrastive learning  
**Retrieval**: FAISS exact nearest-neighbour search over learned embeddings

### Overview
This notebook builds a visual similarity search system for paintings using self-supervised contrastive learning. Given a query painting, the system retrieves visually similar works from the NGA collection — capturing similarities in composition, pose, iconographic style, and subject matter without any human-annotated similarity labels.

**Why self-supervised learning**: The NGA dataset contains no ground truth similarity annotations — there are no labels indicating which paintings are "similar." Self-supervised contrastive learning (SimCLR) circumvents this by deriving a training signal directly from the images: two differently augmented views of the same painting should map to nearby points in embedding space, while different paintings should be far apart. The model learns what visual features are consistent within a painting and discriminative across paintings — exactly the features useful for similarity retrieval.

**References**:
- Chen et al. (2020). *A Simple Framework for Contrastive Learning of Visual Representations*. ICML 2020. arXiv:2002.05709
- Tan & Le (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML 2019
- Johnson et al. (2019). *Billion-scale similarity search with GPUs*. IEEE Transactions on Big Data (FAISS)

Task 2 of 2 for submission. Task 1 here: https://github.com/hexager/cnn-rnn/tree/main
