# Financial Fraud Detection Using Hybrid Graph Neural Networks

Detecting illicit Bitcoin transactions with GraphSAGE, Graph Transformer, GATv2, and a learnable gated hybrid ensemble on the Elliptic Bitcoin Transaction Dataset.

> **Recorded result:** In the executed notebook run, GraphSAGE achieved **98.63% test accuracy**, while the Hybrid GNN achieved the highest illicit-transaction **recall of 95.75%** and the highest **ROC-AUC of 0.9917**.

## Overview

Cryptocurrency fraud is relational: a transaction's risk is influenced not only by its own attributes, but also by the transactions connected to it. This project models Bitcoin activity as a graph in which transactions are nodes and payment flows are edges.

The project implements and compares four graph neural network architectures:

- **Enhanced GraphSAGE** for multi-hop neighborhood aggregation
- **Graph Transformer** for multi-head attention over graph neighborhoods
- **GATv2** for dynamic edge-level attention
- **Hybrid GNN** for node-specific fusion of all three learned representations

The pipeline includes data preprocessing, exploratory analysis, graph construction, class-imbalance handling, model training, evaluation, visualization, checkpoint export, and a Gradio inference dashboard.

## Why This Project

Traditional tabular classifiers treat transactions as independent observations. That assumption discards network structure such as fraud clusters, suspicious counterparties, and multi-hop transaction patterns. Graph neural networks preserve these relationships and allow each transaction representation to incorporate information from its neighborhood.

This project explores whether different GNN inductive biases capture complementary fraud signals and whether a learned gating mechanism can combine them effectively.

## Dataset

The project uses the [Elliptic Bitcoin Transaction Dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set).

| Property | Value used by the notebook |
|---|---:|
| Raw transactions | 203,769 |
| Raw transaction flows | 234,355 |
| Labeled transactions retained | 46,564 |
| Licit transactions | 42,019 |
| Illicit transactions | 4,545 |
| Raw node features | 165 |
| Laplacian positional features | 16 |
| Final feature dimension | 181 |
| Filtered bidirectional edges | 73,248 |
| Train / validation / test split | 70% / 15% / 15% |

Transactions labeled `unknown` are removed for supervised evaluation. The remaining labels are encoded as:

- `0`: licit
- `1`: illicit

The dataset is imbalanced: approximately 9.8% of the labeled transactions are illicit.

## End-to-End Flow

```mermaid
flowchart TD
    A["Elliptic CSV files"] --> B["Filter unknown labels and map transaction IDs"]
    B --> C["Standardize 165 node features"]
    C --> D["Build a bidirectional transaction graph"]
    D --> E["Add 16 Laplacian positional encodings"]
    E --> F["Create stratified train, validation, and test masks"]
    F --> G["Train GraphSAGE, Graph Transformer, and GATv2"]
    G --> H["Train node-gated Hybrid GNN"]
    H --> I["Evaluate classification and ranking metrics"]
    I --> J["Save checkpoints and serve Gradio inference"]
```

## Model Architectures

| Model | Configuration | Embedding size | Parameters | Main role |
|---|---|---:|---:|---|
| GraphSAGE | 4 `SAGEConv` layers, batch normalization, dropout, input skip projection | 256 | 568,706 | Efficient local and multi-hop aggregation |
| Graph Transformer | 3 `TransformerConv` layers, 8 heads, residual connections, beta gating | 1,024 | 12,928,386 | Attention-based neighborhood modeling |
| GATv2 | 3 `GATv2Conv` layers, 8 heads, residual connections | 512 | 1,839,746 | Dynamic importance weighting of edges |
| Hybrid GNN | Parallel GraphSAGE, Transformer, and GATv2 branches with a softmax gate | 1,792 fused | 18,955,339 | Node-specific fusion of complementary embeddings |

### Hybrid Gating Mechanism

For every transaction node, the Hybrid GNN produces one embedding from each branch. It concatenates the embeddings and passes them through a small multilayer perceptron followed by softmax, producing three weights that sum to one.

The model then scales each branch embedding by its learned weight, concatenates the gated embeddings, and uses a final classifier to predict whether the transaction is licit or illicit. Unlike simple averaging, this allows the model to vary the contribution of each architecture for each node.

## Training Strategy

The notebook uses the following techniques to improve stability and minority-class learning:

- **Focal Loss** with `gamma=2.0`
- Inverse-frequency class weights
- **AdamW** optimization
- Cosine-annealing learning-rate schedule
- Gradient clipping with a maximum norm of `1.0`
- Model-specific early stopping
- Stratified train, validation, and test masks
- Fixed NumPy and PyTorch seed of `42`

Training is full-graph and transductive: all node features and graph connections are available during message passing, while test labels remain excluded from optimization.

## Results

The following values come directly from the executed test-set evaluation stored in the notebook:

| Model | Accuracy | F1 | Precision | Recall | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| **GraphSAGE** | **98.63%** | **0.9304** | **0.9198** | 0.9413 | 0.9903 | **0.9633** |
| Graph Transformer | 93.97% | 0.6183 | 0.8100 | 0.5000 | 0.8935 | 0.6752 |
| GATv2 | 93.79% | 0.5936 | 0.8212 | 0.4648 | 0.8953 | 0.6543 |
| **Hybrid GNN** | 97.37% | 0.8765 | 0.8082 | **0.9575** | **0.9917** | 0.9617 |

### Key Findings

- **GraphSAGE produced the best overall classification result**, leading in accuracy, F1, precision, and average precision.
- **The Hybrid GNN detected the greatest share of illicit transactions**, reaching 95.75% recall.
- The Hybrid GNN also produced the strongest ROC-AUC, indicating effective ranking of illicit transactions across thresholds.
- In the recorded run, the Transformer and GATv2 models stopped early and underperformed GraphSAGE, showing that attention-based graph architectures are more sensitive to optimization and hyperparameter choices.
- The Hybrid model trades some precision for higher recall, which can be useful when the cost of missing fraud is greater than the cost of reviewing additional alerts.

Results can vary with hardware, dependency versions, random initialization, and training conditions. The table above treats the executed notebook output as the source of truth for this repository.

## Evaluation and Visualizations

The notebook generates:

- Class-distribution and split analysis
- PCA and t-SNE projections of raw features
- Sample transaction-graph visualization and degree distribution
- Feature-correlation analysis
- Training-loss and validation-accuracy curves
- Confusion matrices
- ROC and precision-recall curves
- Cross-model metric comparison
- Prediction-score distributions
- Layer-wise GATv2 attention analysis
- t-SNE projections of learned embeddings
- Radar chart and final comparison table

## Gradio Dashboard

The final notebook section generates a Gradio application with four workflows:

1. Upload the Elliptic feature, edge, and class CSV files.
2. Build the graph and inspect its class distribution.
3. Load one or more saved model checkpoints and run full-graph inference with an adjustable decision threshold.
4. Enter a transaction ID to view its predicted class, confidence, and licit/illicit probabilities.

The notebook exports these checkpoint files:

```text
sage_model.pt
gt_model.pt
gat_model.pt
hybrid_model.pt
model_meta.pt
```

The checkpoints are generated artifacts and are not required in Git if they can be reproduced from the notebook. Large checkpoints can instead be stored with Git LFS or attached to a GitHub Release.

## Repository Structure

```text
.
├── .gitignore
├── README.md
└── DL_Project_Final_jaiswal8_akhade.ipynb
```

The Gradio `app.py` file and model checkpoints are generated by the notebook during execution.

## Getting Started

### Recommended: Google Colab

1. Clone this repository or download the notebook.
2. Open `DL_Project_Final_jaiswal8_akhade.ipynb` in Google Colab.
3. Download your Kaggle API token (`kaggle.json`) from **Kaggle > Account > API**.
4. Upload `kaggle.json` to the Colab runtime.
5. Select a GPU runtime if available.
6. Run the notebook cells in order.

The setup cells download and extract the Elliptic dataset, install PyTorch Geometric dependencies, construct the graph, train the models, and generate the evaluation outputs.

### Run the Dashboard

After training and saving the checkpoints, run the deployment cells at the end of the notebook. They generate `app.py`, install Gradio, and start the application:

```bash
python app.py
```

The temporary public URL generated by Gradio expires. For a persistent deployment, package `app.py`, the required checkpoints, and dependencies for a platform such as Hugging Face Spaces.

## Technology Stack

- Python
- PyTorch
- PyTorch Geometric
- pandas and NumPy
- scikit-learn
- NetworkX
- Matplotlib and Seaborn
- Gradio
- Kaggle API

## Limitations

- The experiment uses a random stratified split rather than the dataset's 49-step temporal ordering, so it does not measure out-of-time generalization.
- Training is transductive and uses the complete graph structure during message passing.
- Feature normalization is computed across all labeled nodes in the current notebook; a stricter inductive experiment should fit preprocessing statistics on the training partition only.
- Hyperparameters were selected manually rather than through a systematic search.
- The dashboard requires locally available model checkpoints and dataset files.
- Transaction-level explanations are not yet provided.

## Future Improvements

- Evaluate with chronological train/test splits.
- Add temporal GNN architectures such as EvolveGCN or T-GCN.
- Fit preprocessing only on the training partition for inductive evaluation.
- Add GNNExplainer or Integrated Gradients for transaction-level explanations.
- Tune decision thresholds using precision-recall trade-offs and operational fraud costs.
- Use neighborhood sampling for scalable mini-batch training.
- Pretrain on the dataset's unlabeled transactions before supervised fine-tuning.
- Package the dashboard as a reproducible standalone application.

## Authors

- Shreyas Jaiswal
- Aniket Khade

## Dataset and Usage Note

The Elliptic dataset is distributed separately by its publisher under the license listed on its Kaggle page. Dataset files are not included in this repository. No software license is declared here; add a project license only after all contributors agree on its terms.

## Acknowledgments

This project uses the Elliptic Bitcoin Transaction Dataset introduced for research on anti-money-laundering analysis in cryptocurrency transaction graphs.
