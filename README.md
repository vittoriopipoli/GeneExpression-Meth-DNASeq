# Enhancing Gene Expression Prediction with DNA Methylation Data  

**Official Code Implementation**
---
Proposed Dataset and Multimodal Framework
![](paper_figures/Fig_1.png)
---
## 🚚 1. Installation

### 1.1. Python Environment  
- **Python version:** `3.10.12` 
- `Create` and `activate` a virtual environment (recommended):  
  - `conda create` --name geneexpr python=3.10.12
  - `conda activate` geneexpr
```bash
which pip # Use this command to verify that the correct pip executable is being used. If the path does not match with your environment try to execute 'conda deactivate' or restart your shell.
pip install torch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

---

## 📂 2. Dataset Download

### 2.1. Downaload our dataset
```bash
cd /path_to/GeneExpression-Meth-DNASeq/dataset/
gdown --fuzzy https://drive.google.com/file/d/1j0RPRzRHdx6iggpkipdVOiAw17wBsuF7/view?usp=sharing
unzip dataset_three_tissues_v1_1.zip
cd ..
```
- please record the file’s absolute path and assign it to the `"data_loader.datapath"` parameter within your experimental configuration files.


### 2.2. Download Homo_sapiens.GRCh38
```bash
cd /path_to/GeneExpression-Meth-DNASeq/sequences
gdown --fuzzy https://drive.google.com/file/d/1lB0gBs0rayaH22Pa51DaAvNSscqIcIFI/view?usp=sharing
unzip Homo_sapiens.GRCh38.dna.primary_assembly.zip
cd ..
```
- please record the file’s absolute path and assign it to the `"data_loader.fasta_file"` parameter within your experimental configuration files.


### 2.3. Download HyenaDNA pretrained weights
```bash
cd /path_to/GeneExpression-Meth-DNASeq/pretrained
gdown --fuzzy https://drive.google.com/file/d/1OyHYQpCPa8xrHERn0NpKFuo3_linmj3R/view?usp=sharing
unzip hyenadna-tiny-16k-seqlen-d128.zip
cd ..
```
- please record the file’s absolute path and assign it to the `"trainer.checkpoint"` parameter within your experimental configuration files.

---

## 3. ⚙️ Configuration files
## 3.1. Config files are in /path_to/GeneExpression-Meth-DNASeq/config/
- To execute an experiment, a configuration file must be prepared 

- Example configuration files are available in the `"/path_to/GeneExpression-Meth-DNASeq/config/"` directory

## 3.2. Setup the "datapath" and "fasta_file" path
- Each configuration file contains the parameters listed below, which must be updated before executing the experiment for the first time.

```yaml
data_loader:
  datapath: "/path_to/GeneExpression-Meth-DNASeq/dataset/dataset_three_tissues_v1_1.h5"
  fasta_file: "/path_to/GeneExpression-Meth-DNASeq/sequences/Homo_sapiens.GRCh38.dna.primary_assembly.fa"
```

- Update the `datapath` and `fasta_file` entries to the absolute locations of the files downloaded in the previous steps of this guide.

## 3.3. Setup the "checkpoint" path and "pretrained" flag if using HyenaDNA
- If you are using `HyenaDNA`:
  - ensure that the `"data_loader.use_HyenaTokenizer"` flag is `True`; use `False` for `CoTraGE` and `Xpresso`
  - ensure that the `"trainer.checkpoint"` parameter points to the pretrained weights file and set the `"model.pretrained"` flag to `True`
  - ensure that the `"trainer.reload"` flag is `True`; use `False` for `CoTraGE` and `Xpresso` if you don't specify a model checkpoint

```yaml
data_loader:
  ...
  use_HyenaTokenizer: True

model:
  name: HyenaDNA
  pretrained: True

trainer:
  reload: True
  checkpoint: "/path_to/GeneExpression-Meth-DNASeq/pretrained/hyenadna-tiny-16k-seqlen-d128/weights.ckpt
```

### 3.4. Activate Methylation
- Enable integration of methylation features by setting the `"model.kwargs.features_meth"` parameter to `True`. 
- To restrict the model to DNA sequence input only, set `"model.kwargs.features_meth"` to `False`.

```yaml
model:
  ...
  kwargs: 
    ...
    features_meth: True # False
```

### 3.5 Select a tissue type between `brain`, `breast`, and `lungs`
- The dataset comprises paired gene expression and methylation profiles, and the models predict expression for one tissue at a time. Therefore, ensure that the tissue specified by the `"data_loader.label_column"` parameter corresponds to the methylation feature setting `"data_loader.brain_methylation_features"`, so that both are configured for the same tissue. 

- The example below illustrates a configuration for the brain tissue; alternative valid values are indicated in the accompanying comments.

```yaml
data_loader:
  ...
  label_column: 'brain_label' # breast_label # lungs_label
  meth_column: 'brain_methylation_features' # breast_methylation_features # lungs_methylation_features
```

### 3.6. 🧬 Set DNA sequence length
- Specify the data_loader parameters `k1` and `k2`, where:
  - `k1` denotes the number of base pairs upstream of the transcription start site (TSS) 
  - and `k2` denotes the number of base pairs downstream of the TSS.
- Configure the model’s input DNA sequence length by setting the `"model.kwargs.seq_len"` parameter.
```yaml
data_loader:
  ...
  k1: 4096 #8192 #16384 
  k2: 4096 #8192 #16384 

model:
  ...
  kwargs:
    seq_len: 8192 #16384 #32768 
```

### 3.7 Excluding ChrX and ChrY from training set
- It is possible to exclude ChrX and ChrY from the training set setting the parameter `"data_loader.exclude_chrX_and_chrY"` to `True`.
```yaml
data_loader:
  ...
  exclude_chrX_and_chrY: True
```

### 3.8. 📈 Wandb 
- This project employs Weights & Biases (`wandb`) to log performance metrics, loss values, and model gradients throughout training. 
- All metrics are recorded at each epoch for the training, validation, and test splits.

```yaml
wandb:
  mode: online
```

- this parameter will be passed to the `main.py` script

```python
wandb.init(
        project="geneexpression",
        name=f"{config.model.name}_{config.model.kwargs.seq_len}_{config.data_loader.label_column}_seed{config.seed}_{exp_type}",
        config=unmunchify(config),
        mode=config.wandb.mode,
        settings=wandb.Settings(_service_wait=900)
    )
```

### 3.9. 💡 Pro Tips
- The data loader retrieves each gene's sequence online during runtime. To accelerate training by preloading the sequences into RAM at initialization, set the `"data_loader.load_in_RAM"` flag to `True`. This option is recommended during production runs, where faster training is preferable, but it can be disabled during debugging to reduce initialization time and memory usage.

## 4. 🚀 Main.py
### 4.1. Argument description
- The main.py parses arguments as follows:
```python
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("-c", "--config", default="config.yaml",
                            help="the config file to be used to run the experiment", required=True)
    arg_parser.add_argument("--verbose", action='store_true', help="Log also to stdout")
    arg_parser.add_argument("--debug", action='store_true', help="debug, no wandb")
    arg_parser.add_argument("project_dir", default="./results",
                            type=str, help="Folder where to store the execution")
    arg_parser.add_argument("--seed", default=None, type=int, help="Random Seed")                            
    args = arg_parser.parse_args()
```
- Use the `--config` option to specify the path to your configuration file (e.g., `"/path_to/GeneExpression-Meth-DNASeq/config/<your_config>"`)
- Set the `--project_dir` argument to the results directory `"/path_to/GeneExpression-Meth-DNASeq/results/"`
- Set the `--seed` to define a deterministic random seed for reproducibility.
### 4.2. Launch
- After activating the virtual environment, execute the following command:
```bash
python main.py --config "/path_to/GeneExpression-Meth-DNASeq/config/<your_config>" --verbose --seed 42
```
- Upon successful execution, the following files will appear in `"/path_to/GeneExpression-Meth-DNASeq/results/<run_ID>"`:

  - `checkpoint.pt`: Model parameters saved at the epoch corresponding to the lowest validation loss.
  - `config.yaml`: A copy of the configuration file used for the experiment.
  - `output.log`: The program output log.
  - `scatter.csv`: A csv file of test‐set predictions generated using the model weights from the epoch of lowest validation loss and groundtruth values.
  - `scatter.png`: A scatter plot of test‐set predictions generated using the model weights from the epoch of lowest validation loss; its legend indicates the Spearman correlation coefficient, the coefficient of determination R², and the number of data points.
  ![](paper_figures/mod/example_scatter.png)
