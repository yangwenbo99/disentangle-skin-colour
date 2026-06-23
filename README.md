# Automated Disentangling Analysis of Skin Colour for Lesion Images

This is the code repository for the paper "Automated Disentangling Analysis of Skin Colour for Lesion Images" (arXiv version available at <https://arxiv.org/abs/2602.19055>, to be published in a conference proceeding).  I am still working on polishing the documentation and annotation, but the codebase should contain all the necessary components to reproduce the training and testing of the skin colour model. 

## Dataset

Example data processing commands:

```bash
mkdir ../train_620/
python resize.py -i ../train/ -o ../train_620/
mkdir ../train_620_lmdb
python lmdb_pack.py -o ../train_620_lmdb/ -d ../train_620/ -f ../train_620/res.csv

time python find_edges.py -i ../train_620/ -o ../train_620_edge/
time python lmdb_pack.py -o ../train_620_edge_lmdb/ -d ../train_620_edge/ -f ../train_620_edge/res.csv

```
