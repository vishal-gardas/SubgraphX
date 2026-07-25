# ⬛ Inside the Black Box: Demystifying Graph Neural Networks 
### Explaining GNN Predictions with SubgraphX

This repository demonstrates how to train a Graph Neural Network (GNN) and peer inside its "black box" to understand *why* it makes certain predictions. It implements a fully functioning **Graph Isomorphism Network (GIN)** and uses the **SubgraphX** explanation method to highlight the exact chemical substructures that drive the model's decisions.

---

## 🔎 Background

### The Challenge of GNN Explainability
Graph Neural Networks (GNNs) have achieved state-of-the-art performance on graph-structured data (like molecules, social networks, and financial graphs). However, their complex architecture—where node features are recursively aggregated from neighboring nodes through multiple message-passing layers—makes them notoriously difficult to interpret. When a GNN classifies a molecule as toxic, researchers need to know *which specific atoms or chemical bonds* caused that classification.

### SubgraphX to the Rescue
[SubgraphX](https://arxiv.org/abs/2102.05152) is an advanced explainability method that identifies the most important connected subgraph for a given GNN prediction. Since the number of possible subgraphs grows exponentially with the size of the graph, SubgraphX uses **Monte Carlo Tree Search (MCTS)** to efficiently explore the search space. It prunes less important nodes and balances exploration (trying unvisited pruning paths) with exploitation (focusing on subgraphs that retain high GNN confidence) using the Upper Confidence Bound for Trees (UCT) formula.

---

## 🗃️ The Dataset: MUTAG

The notebook uses the **MUTAG** dataset, a standard benchmark in graph classification:
* **Domain:** Chemistry / Bioinformatics
* **Size:** 188 small molecules (graphs).
* **Nodes:** Atoms (with 7 discrete node features representing atom types like Carbon, Nitrogen, Oxygen, etc.).
* **Edges:** Chemical bonds.
* **Task:** Binary classification to predict whether a molecule has a mutagenic effect on the *Salmonella typhimurium* bacterium.

---

## 🛠️ Key Components & Architecture

The entire workflow is contained within a single interactive Jupyter Notebook: `SubgraphX.ipynb`.

### 1. The GNN (`GIN_SubgraphX`)
We implement a **Graph Isomorphism Network (GIN)**. 
- **Why GIN?** GIN layers are mathematically proven to be as expressive as the Weisfeiler-Lehman (WL) graph isomorphism test, making them highly capable of distinguishing complex graph structures.
- **Architecture:** 3 layers of message passing, where each layer updates atom embeddings using a Multi-Layer Perceptron (MLP) and ReLU activations. 
- **Readout:** A global max-pooling layer collapses the final atom embeddings into a single graph-level vector, which is passed to a classifier to output the probability of mutagenicity.

### 2. The Explainer (`SubgraphX` & `MCTS`)
- **Search Tree:** The root node represents the entire molecule. Child nodes represent subgraphs created by pruning one node at a time (prioritizing the removal of high-degree nodes).
- **Accurate Subgraph Evaluation:** When evaluating a candidate explanation, the isolated nodes are completely removed from the tensor graph structure. This ensures that the global max-pooling layer only aggregates features from the atoms *inside* the explanation subgraph.
- **Scoring:** The "reward" for each subgraph during the MCTS rollout is simply the GNN's confidence score (probability) that the subgraph alone belongs to the predicted class.

### 3. Visualization
Using `NetworkX` and `Matplotlib`, the notebook plots the molecules.
- **Blue Nodes / Gray Edges:** Standard atoms and bonds.
- **Red Nodes & Edges:** The highly influential subgraph identified by SubgraphX (often corresponding to known toxicophores like `NO2` groups or specific carbon rings).

---


## 📝 Notebook Structure

The notebook is structured chronologically:
1. **Imports & Configuration:** Sets up random seeds and hyperparameters.
2. **Dataset Loading:** Downloads and splits the MUTAG dataset.
3. **Train Model:** Instantiates the GIN model and trains it for 300 epochs, achieving high AUC on the test set.
4. **Explain Model:** Implements the custom `MCTSNode`, `MCTS`, and `SubgraphX` classes.
5. **Run Explainer:** Runs the MCTS algorithm on a sample of MUTAG molecules and plots the resulting visual explanations.

---

## 📚 References

* **SubgraphX Paper:** Yuan, Hao, et al. *"On Explainability of Graph Neural Networks via Subgraph Explorations."* ICML 2021. [arXiv:2102.05152](https://arxiv.org/abs/2102.05152)
* **GIN Paper:** Xu, Keyulu, et al. *"How Powerful are Graph Neural Networks?"* ICLR 2019. [arXiv:1810.00826](https://arxiv.org/abs/1810.00826)
* **PyTorch Geometric:** [PyG Documentation](https://pytorch-geometric.readthedocs.io/)
