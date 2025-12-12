This directory is meant to be moved inside of the `EagleMeshTransformer` directory
To use it, you also need to download the NsCircle dataset from https://doi.org/10.5281/zenodo.7870707 

You should then be able to train the ViT model on the NsCircle dataset just by replacing the Dataset instantiation with 

```train_dataset = NsCircleDataset(
    path='../graphs4cfd/NsCircle',
    mode='train',
    steps=100,
    max_cluster_size=args.n_cluster
)
valid_dataset = NsCircleDataset(
    path='../graphs4cfd/NsCircle',
    mode='valid',
    steps=100,
    max_cluster_size=args.n_cluster
)```

in the `train_graphvit.py` file