#!/bin/bash
##  Asking for 1 node, and 6 cores - the next line asks for 1 GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -o outLogPINN_divab_dataDecay
#SBATCH -e errLogPINN_divab_dataDecay
#SBATCH -t 48:00:00

# resume from checkpoint
# python train_graphvit_pinn.py --dataset-path /home/nour/eagle/eagle_dataset/Eagle_dataset --cluster-path /home/nour/eagle/eagle_dataset/Eagle_dataset --run-id "graphvit_pinn_2_res1" --output-path "trained_models/graphvit_pinn_2" --n-cluster=10 --batch-size 1 --w-size 256 --lambda-div 1.0 --lambda-mom 0.1 --lambda-spec 0.05 --spec-grid 64 --dt 1.0 --rho 1.0 --nu 1e-3 --resume-ckpt /home/nour/eagle/EagleMeshTransformer/trained_models/graphvit_pinn_2/graphvit_pinn_2/graphvit_pinn_2.nn --resume-epoch 27
# python train_graphvit_pinn.py --dataset-path /home/nour/eagle/eagle_dataset/Eagle_dataset --cluster-path /home/nour/eagle/eagle_dataset/Eagle_dataset --run-id "graphvit_pinn_divab_res1" --output-path "trained_models/graphvit_pinn_divab" --n-cluster=10 --batch-size 1 --w-size 256 --lambda-div 1.0 --dt 1.0 --rho 1.0 --nu 1e-3 --resume-ckpt /home/nour/eagle/EagleMeshTransformer/trained_models/graphvit_pinn_divab/graphvit_pinn_divab/graphvit_pinn_divab.nn --resume-epoch 35
# python train_graphvit_pinn.py --dataset-path /home/nour/eagle/eagle_dataset/Eagle_dataset --cluster-path /home/nour/eagle/eagle_dataset/Eagle_dataset --run-id "graphvit_pinn_divmomab_res1" --output-path "trained_models/graphvit_pinn_divmomab" --n-cluster=10 --batch-size 1 --w-size 256 --lambda-div 1.0 --lambda-mom 0.1 --dt 1.0 --rho 1.0 --nu 1e-3 --resume-ckpt /home/nour/eagle/EagleMeshTransformer/trained_models/graphvit_pinn_divmomab/graphvit_pinn_divmomab/graphvit_pinn_divmomab.nn --resume-epoch 46

# train from scratch 
# python train_graphvit_pinn.py --dataset-path /home/nour/eagle/eagle_dataset/Eagle_dataset --cluster-path /home/nour/eagle/eagle_dataset/Eagle_dataset --run-id "graphvit_pinn_data_decay" --output-path "trained_models/graphvit_pinn_data_decay" --n-cluster=10 --batch-size 1 --w-size 256 --lambda-div 1.0 --lambda-mom 0.1 --lambda-spec 0.05 --spec-grid 64 --dt 1.0 --rho 1.0 --nu 1e-3 --data-decay-start 20 --data-decay-epochs 10 --data-min-factor 0.5
python train_graphvit_pinn.py --dataset-path /home/nour/eagle/eagle_dataset/Eagle_dataset --cluster-path /home/nour/eagle/eagle_dataset/Eagle_dataset --run-id "graphvit_pinn_divab_data_decay" --output-path "trained_models/graphvit_pinn_divab_data_decay" --n-cluster=10 --batch-size 1 --w-size 256 --lambda-div 1.0 --dt 1.0 --rho 1.0 --nu 1e-3 --data-decay-start 20 --data-decay-epochs 10 --data-min-factor 0.5
# python train_graphvit_pinn.py --dataset-path /home/nour/eagle/eagle_dataset/Eagle_dataset --cluster-path /home/nour/eagle/eagle_dataset/Eagle_dataset --run-id "graphvit_pinn_divmomab" --output-path "trained_models/graphvit_pinn_divmomab" --n-cluster=10 --batch-size 1 --w-size 256 --lambda-div 1.0 --lambda-mom 0.1 --dt 1.0 --rho 1.0 --nu 1e-3

sleep 10