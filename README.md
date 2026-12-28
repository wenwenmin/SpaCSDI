# SpaCSDI

We introduce SpaCSDI (Cross-slice Deconvolution and Integration), a unified end-to-end framework that simultaneously performs cell-type deconvolution, cross-slice alignment, spatial-domain identification, and gene expression denoising within a shared latent representation space. SpaCSDI employs a dual-graph encoder that couples local spatial topology with global transcriptional similarity and integrates self-supervised, contrastive, and adversarial learning to enhance cross-slice consistency while preserving biological heterogeneity. Supervised signals further guide the inference of cell-type proportions and spatial domains.

![Overview of the SpaCSDI framework](fig1.png)

## System environment

The experiments reported in the manuscript were conducted using Python 3.9 and PyTorch 1.12.1.

To run `SpaCSDI` with GPU acceleration, install [PyTorch](https://pytorch.org) with CUDA support first. The dependencies used for SpaCSDI and the baseline methods are listed in the [requirements.txt](requirements.txt) file.

## Datasets and experimental results

The processed spatial transcriptomics datasets and associated reference data used in this study are publicly available on [Zenodo](https://doi.org/10.5281/zenodo.25274603).

The collection includes six datasets:

- Human colorectal cancer (CRC)
- Human HER2-positive breast cancer (HER2ST)
- Developing human heart (HDH)
- Human dorsolateral prefrontal cortex (DLPFC)
- Simulated multi-slice spatial transcriptomics data
- Mouse liver spatial transcriptomics data

Model predictions and latent embeddings are available on [Zenodo (Version 1)](https://doi.org/10.5281/zenodo.25324114). These results include predicted cell-type proportions, spatial-domain prediction scores, and predicted spatial-domain labels, where applicable.

Numerical source data for Figs. 2E, 3B, 4D, 5D, and 6D are provided in `Supplementary_Data_1.xlsx` on [Zenodo (Version 2)](https://doi.org/10.5281/zenodo.25710831).

The archived source code for SpaCSDI is available on [Zenodo](https://doi.org/10.5281/zenodo.25271507).

## Run SpaCSDI models

### Quick Start

This section provides a step-by-step guide to running SpaCSDI locally.

1. **Set up the environment**

   Clone the repository and create a Python environment.

   ```bash
   git clone https://github.com/wenwenmin/SpaCSDI.git
   cd SpaCSDI
   conda create -n spacsdI python=3.9 -y
   conda activate spacsdI
   ```

   Install PyTorch 1.12.1 with the appropriate CUDA support for your system, following the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/).

   Install the remaining dependencies.

   ```bash
   pip install -r requirements.txt
   ```

2. **Get the data**

   Download the processed datasets and associated reference data from [Zenodo](https://doi.org/10.5281/zenodo.25274603). Extract the required files and place them in a local directory, such as `datasets/`.

   The following example shows the repository structure and the suggested location for the downloaded data.

   ```text
   SpaCSDI/
   ├── README.md
   ├── requirements.txt
   ├── fig1.png
   ├── datasets/
   │   └── ...                    # Place downloaded data here
   └── SpaCSDI_GitHub/
       ├── Baselines/
       ├── model/
       │   ├── dataset.py
       │   └── ...
       ├── data_prepare.ipynb
       ├── Run_Simulated_data.ipynb
       ├── evaluate_DLPFC.ipynb
       └── main_code.py
   ```

3. **Prepare simulated and intermediate data**

   Refer to the provided notebook [data_prepare.ipynb](SpaCSDI_GitHub/data_prepare.ipynb) and script [dataset.py](SpaCSDI_GitHub/model/dataset.py) for data preprocessing, simulated data generation, and intermediate file preparation.

   Update the input and output paths according to your local directory structure before running the corresponding preprocessing steps.

4. **Configure paths**

   Update the dataset and output paths in [main_code.py](SpaCSDI_GitHub/main_code.py) to match your local setup.

   In particular, configure the following paths for the cell-type deconvolution and spatial-domain identification tasks:

   - The input tissue sections specified in `files`.
   - The intermediate data files loaded using `ad.read_h5ad()`.
   - The output directory specified by `outdir`.

5. **Run the experiment**

   Navigate to the `SpaCSDI_GitHub` directory and execute `main_code.py`.

   ```bash
   cd SpaCSDI_GitHub
   python main_code.py
   ```

   The prediction results and trained model parameters are saved in the specified output directories.

## Helpful References

1. **End-to-end example**

   See [Run_Simulated_data.ipynb](SpaCSDI_GitHub/Run_Simulated_data.ipynb) for an example of running SpaCSDI on simulated spatial transcriptomics data.

2. **Baselines**

   The baseline methods used for comparison in the manuscript are provided in the [Baselines](SpaCSDI_GitHub/Baselines/) directory.

3. **Evaluation demo**

   Comparative analyses and visualizations using the DLPFC dataset are demonstrated in [evaluate_DLPFC.ipynb](SpaCSDI_GitHub/evaluate_DLPFC.ipynb).

The notebooks can be executed step by step to examine the input data, intermediate results, and model outputs.

## Citing

If you use SpaCSDI in your research, please cite the following work:

**SpaCSDI reveals cancer and developmental progression through cross slice deconvolution in spatial transcriptomics**

Lin Huang, Fangfang Zhu, Yi Xiong, Lihua Zhang, and Wenwen Min.

The archived source code is available at [https://doi.org/10.5281/zenodo.25271507](https://doi.org/10.5281/zenodo.25271507).

## Contact

If you have any questions, please contact [huanglin212@aliyun.com](mailto:huanglin212@aliyun.com) and [minwenwen@ynu.edu.cn](mailto:minwenwen@ynu.edu.cn).
