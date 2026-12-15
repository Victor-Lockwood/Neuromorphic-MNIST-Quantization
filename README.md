# Neuromorphic Computing - MNIST Quantization
The paper ``Evaluation of Spiking Neural Network Architecture  for Image Classification Using Binary Encoding'' describes a method for 
quantization of the MNIST dataset wherein pixel values are denormalized, rescaled and thresholded to a binary value and are then used to 
train and test a spiking neural network (SNN).  They claim high accuracy is achieved in their quantized case and believe this is indicative 
of low-precision data being suitable for this classification task.  This work seeks to partially replicate their results, compare against 
a baseline case and attempt to apply this quantization technique against the Fashion MNIST dataset, a similar classification task on a dataset 
with arguably more complex features.  Many details are missing from the original paper, making a full replication of the experiment infeasible.  
Missing hyperparameters are selected from a tutorial suspected to be the basis of the original experiment (Eshraghian et al. 2023), and while some found patterns are comparable 
to their results, not all findings from the original paper were found.  Claude was used in the creation of this experiment but was mainly limited
to use in debugging, clarification where necessary, and generation of the code used for producing graphs in the Jupyter notebooks.  AI-generated Google search results were also utilized.

## Usage
Be sure to create a directory called `data` in the root of the folder.Install the requirements in `requirements.txt` and run the script in `train.py`. This script runs the full training sweep for all combinations of
number of time steps and hidden sizes in the spiking neural network for all four cases (encoded MNIST, non-encoded MNIST, encoded Fashion MNIST and
non-encoded Fashion MNIST).  Results are saved to CSV files in the data folder.  Once results are collected, all four Jupyter notebooks can be run
to visualize the collected results.

# References
Eshraghian, J. K., Ward, M., Neftci, E. O., Wang, X., Lenz, G., Dwivedi, G., ... & Lu, W. D. (2023). Training spiking neural networks using lessons from deep learning. Proceedings of the IEEE, 111(9), 1016-1054.

Zhang, L. (2025, December). Evaluation of Spiking Neural Network Architecture for Image Classification Using Binary Encoding. 
In 2025 5th International Conference on Computational Modeling, Simulation and Data Analysis (CMSDA) (pp. 181-187). IEEE.
