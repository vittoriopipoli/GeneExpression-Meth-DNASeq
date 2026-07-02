import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, Subset, SequentialSampler, SubsetRandomSampler
from .dataloader_utils import uint_seq, string_to_uint8_array_custom, pad_string
import kipoiseq
from kipoiseq import Interval
from kipoiseq.extractors import FastaStringExtractor
import pyfaidx
import gzip
import time
from tqdm import tqdm
import time
import pyBigWig
from .HyenaDNA_Tokenizer import CharacterTokenizer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PowerTransformer


best_transformations = {
            'brain_methylation_features': {
                'meth_feature_sum': 'log10_eps0.1',
                'meth_feature_mean': 'yeo_johnson',
                'meth_feature_max': 'log10_eps0.1',
                'meth_feature_std': 'yeo_johnson',
                'meth_feature_percent_nonzero': 'yeo_johnson',
            },
            'breast_methylation_features': {
                'meth_feature_sum': 'log10_eps0.1',
                'meth_feature_mean': 'yeo_johnson',
                'meth_feature_max': 'yeo_johnson',
                'meth_feature_std': 'yeo_johnson',
                'meth_feature_percent_nonzero': 'yeo_johnson',
            },
            'lungs_methylation_features': {
                'meth_feature_sum': 'log10_eps0.1',
                'meth_feature_mean': 'yeo_johnson',
                'meth_feature_max': 'log10_eps0.1',
                'meth_feature_std': 'yeo_johnson',
                'meth_feature_percent_nonzero': 'yeo_johnson',
            },
            'engineered_methylation_features_brain': {
                'meth_feature_sum': 'log10_eps0.1',
                'meth_feature_mean': 'yeo_johnson',
                'meth_feature_max': 'log10_eps0.1',
                'meth_feature_std': 'yeo_johnson',
                'meth_feature_percent_nonzero': 'yeo_johnson',
            },
            'engineered_methylation_features_breast': {
                'meth_feature_sum': 'log10_eps0.1',
                'meth_feature_mean': 'yeo_johnson',
                'meth_feature_max': 'yeo_johnson',
                'meth_feature_std': 'yeo_johnson',
                'meth_feature_percent_nonzero': 'yeo_johnson',
            },
            'engineered_methylation_features_lungs': {
                'meth_feature_sum': 'log10_eps0.1',
                'meth_feature_mean': 'yeo_johnson',
                'meth_feature_max': 'log10_eps0.1',
                'meth_feature_std': 'yeo_johnson',
                'meth_feature_percent_nonzero': 'yeo_johnson',
            }            
        }

def apply_transformations(data, meth_features, train_indices, valid_indices, test_indices):
    
    features_df = pd.DataFrame(
        data[meth_features].tolist(),
        index=data.index,
        columns=['meth_feature_sum', 'meth_feature_mean', 'meth_feature_max', 'meth_feature_std', 'meth_feature_percent_nonzero']
    )

    
    train_df = features_df.loc[train_indices].reset_index(drop=True)
    val_df = features_df.loc[valid_indices].reset_index(drop=True)
    test_df = features_df.loc[test_indices].reset_index(drop=True)

    transformations = best_transformations[meth_features]

    
    for feature, transformation in transformations.items():
        if transformation == 'log10_eps0.1':
            
            train_df[feature] = np.log10(train_df[feature] + 0.1)
            val_df[feature] = np.log10(val_df[feature] + 0.1)
            test_df[feature] = np.log10(test_df[feature] + 0.1)
        
        elif transformation == 'yeo_johnson':
            
            pt = PowerTransformer(method='yeo-johnson')
            train_df[feature] = pt.fit_transform(train_df[[feature]])
            val_df[feature] = pt.transform(val_df[[feature]])
            test_df[feature] = pt.transform(test_df[[feature]])

    
    scaler = StandardScaler()
    train_df_scaled = scaler.fit_transform(train_df)
    val_df_scaled = scaler.transform(val_df)
    test_df_scaled = scaler.transform(test_df)

    
    train_final = list(train_df_scaled)
    val_final = list(val_df_scaled)
    test_final = list(test_df_scaled)

    return train_final, val_final, test_final


def get_sequence(chromosome_sizes, chromosome, start, end, fasta_extractor, genomic_strand,  use_HyenaTokenizer=False, hyena_tokenizer=None):
    target_interval = kipoiseq.Interval(chromosome, start, end, strand=genomic_strand)
        #print('----->',self._chromosome_sizes.keys())

    chromosome_length = chromosome_sizes[target_interval.chrom]
    trimmed_interval = kipoiseq.Interval(target_interval.chrom,
                        max(target_interval.start, 0),
                        min(target_interval.end, chromosome_length),
                        strand=genomic_strand
                        )
    # pyfaidx wants a 1-based interval
    sequence = fasta_extractor.extract(trimmed_interval, use_strand=True)
    sequence = pad_string(sequence, target_interval, chromosome_length)   
    if use_HyenaTokenizer:
        sequence = hyena_tokenizer(sequence)
        sequence = torch.tensor(sequence["input_ids"])
    else:
        sequence = string_to_uint8_array_custom(sequence)
    return sequence

def extract_tracks(bigwig_files, chromosome, start, end):
    tracks = {}
    for track_name, bw in bigwig_files.items():
        # Initialize an array to hold the values for current track
        track_data = np.zeros(end - start)

        # Fetch intervals and values within the requested region
        intervals = bw.intervals(chromosome, start, end)

        # If there are any intervals, fill in the track data
        if intervals:
            for iv_start, iv_end, value in intervals:
                # Convert interval coordinates to zero-based index relative to start
                idx_start = max(iv_start - start, 0)
                idx_end = min(iv_end - start, end - start)
                track_data[idx_start:idx_end] = value

        tracks[track_name] = track_data
        return tracks

class GeneExpressionDataset(Dataset):
    def __init__(self, 
                        datapath="path_to/GeneExpression-Meth-DNASeq/dataset/", 
                        slack=128, 
                        k1=2**15, 
                        k2=2**15, 
                        xpresso_split=True,                         
                        fasta_file = "path_to/GeneExpression-Meth-DNASeq/fasta_file/", 
                        # track_csv_path="path_to/sequences/CTB_targets_1M_k128.csv",
                        use_HyenaTokenizer=False, 
                        label_column="log10_median_ep0.1",
                        meth_column="meth",
                        load_in_RAM=False,
                        use_sequences=True,
                        exclude_chrX_and_chrY=False
                        ):
        self.datapath = datapath
        self.xpresso_split = xpresso_split
        self.load_in_RAM = load_in_RAM
        self.use_HyenaTokenizer = use_HyenaTokenizer
        self.label_column = label_column
        self.meth_column = meth_column
        self.use_sequences = use_sequences
        self.exclude_chrX_and_chrY = exclude_chrX_and_chrY
        
        if self.use_HyenaTokenizer:
            self.hyena_tokenizer = CharacterTokenizer(
                characters=['A', 'C', 'G', 'T', 'N'],  # add DNA characters, N is uncertain
                model_max_length=k1 + k2 + 2,  # to account for special tokens, like EOS
                add_special_tokens=False,  # we handle special tokens elsewhere
                padding_side='left', # since HyenaDNA is causal, we pad on the left
            )
        else:
            self.hyena_tokenizer = None
        self.fasta_file = fasta_file
        self.fasta_extractor = FastaStringExtractor(fasta_file, use_strand=True, force_upper=True)
        self.chromosome_sizes = {k: len(v) for k, v in pyfaidx.Fasta(fasta_file).items()}  
                
        dataset = pd.read_hdf(self.datapath, key="df", mode="r")
    
        self.data  = dataset
        if self.load_in_RAM:
            if self.use_HyenaTokenizer:
                hyena_tokens = 2
            else:
                hyena_tokens = 0
            print("loading DNA sequences in RAM, it will take a while but training will be faster")
            sequences = np.empty((len(self.data), k1 + k2 + hyena_tokens), dtype=np.uint8)
            i = 0
            for idx, row in tqdm(self.data.iterrows()):
                chromosome = row['chromosome_name']
                genomic_strand = row["genomic_strand"]
                TSS = row["TSS"]
                start = TSS-k1-1
                end = TSS+k2-1
                sequence = get_sequence(self.chromosome_sizes, chromosome, start, end, self.fasta_extractor, genomic_strand, self.use_HyenaTokenizer, self.hyena_tokenizer)
                sequences[i] = sequence
                i += 1
            self.data['sequence'] = list(sequences)
        # self.data = self.data.drop("sequence", axis=1)

        # if len(track_csv_path) != None:
        #     self.track_df = pd.read_csv(track_csv_path)
        
        
        if self.xpresso_split:
            self.test  = dataset[dataset['split']=='test'].index
            self.val   = dataset[dataset['split']=='valid'].index
            self.train = dataset[dataset['split']=='train'].index
        else:
            if self.exclude_chrX_and_chrY:
                dataset = dataset.query('chromosome_name != "X" & chromosome_name != "Y"')
                print("Removed X and Y chromosomes from the dataset")
            self.test  = dataset[dataset['chromosome_name']=='12'].index
            self.val   = dataset[dataset['chromosome_name']=='6'].index
            self.train = dataset.query('chromosome_name != "12" & chromosome_name != "6"').index

        
        #label normalization
        scaler  = StandardScaler()
        self.data[self.label_column] = np.log10(self.data[self.label_column].values + 0.1) 
        self.data.loc[self.train, self.label_column] = scaler.fit_transform(self.data.loc[self.train, self.label_column].values.reshape(-1,1))
        self.data.loc[self.val, self.label_column]   = scaler.transform(self.data.loc[self.val, self.label_column].values.reshape(-1,1))
        self.data.loc[self.test, self.label_column]  = scaler.transform(self.data.loc[self.test, self.label_column].values.reshape(-1,1))
        
        #methylation features normalization
        train_final, val_final, test_final = apply_transformations(self.data, self.meth_column, self.train, self.val, self.test)
        data_train = self.data.loc[self.train]
        data_train[self.meth_column] = list(train_final)
        data_val = self.data.loc[self.val]
        data_val[self.meth_column] = list(val_final)
        data_test = self.data.loc[self.test]
        data_test[self.meth_column] = list(test_final)

        self.data = pd.concat([data_train, data_val, data_test])
        self.data = self.data.sort_index()

        self.center = 128+2**16
        self.leftpos  = self.center-k1-1
        self.rightpos = self.center+k2-1
        self.maxlen = self.rightpos-self.leftpos
        self.k1 = k1
        self.k2 = k2
        # print(self.data)
        # print(self.test)
        # print(self.val)
        # print(self.train)

    def get_train_indexes(self):
        return self.train
    
    def get_val_indexes(self):
        return self.val
    
    def get_test_indexes(self):
        return self.test   

    def __len__(self):
        return len(self.data)

    def get_gene_from_name(self, gene_name):
        """
        Returns the sample given the name of the gene.
        """
        idx_list = self.data[self.data['gene_name'] == gene_name].index.tolist()
        samples = [self.__getitem__(idx) for idx in idx_list]
        return samples if len(samples) > 1 else samples

    def get_gene_from_id(self, gene_id):
        """
        Returns the sample given the ID of the gene.
        """
        idx_list = self.data[self.data['gene_id'] == gene_id].index.tolist()
        samples = [self.__getitem__(idx) for idx in idx_list]
        return samples if len(samples) > 1 else samples

    def __getitem__(self, idx):
        row = self.data.loc[idx]
        tracks = {}

        chromosome = row['chromosome_name']
        genomic_strand = row["genomic_strand"]
        gene_id = row["gene_id"]
        gene_name = row["gene_name"]

        #2
        #TSS = row["Xpresso_TSS"] # TSS # Xpresso_TSS
        TSS = row["TSS"] # TSS # Xpresso_TSS

        #halflife = torch.tensor(row["halflife"], dtype=torch.float32) # TSS
        start = TSS-self.k1-1
        end = TSS+self.k2-1
        
        if self.use_sequences:
            if self.load_in_RAM:
                sequence = row['sequence']
            else:
                sequence = get_sequence(self.chromosome_sizes, chromosome, start, end, self.fasta_extractor, genomic_strand, self.use_HyenaTokenizer, self.hyena_tokenizer)
        else:
            sequence = torch.zeros(1, dtype=torch.uint8)
            
        #3
        features_meth = torch.tensor(row[self.meth_column], dtype=torch.float32)

        #4
        label = row[self.label_column]

        # print("extract seq time = ", end_time1-start_time1)

        #5
        #sample = {'input': {'sequence':sequence}, 'label': label, 'chr':chromosome, 'idx':idx, 'tracks':tracks}
        sample = {'input': {'sequence':sequence, 
                    'features_meth': features_meth }, 
                    'label': label, 
                    'chr':chromosome, 
                    'idx':idx, 
                    'tracks':tracks,
                    'gene_id': gene_id,
                    'gene_name': gene_name,
                    'TSS': TSS,
                    'genomic_strand': genomic_strand}

        return sample
    
if __name__=="__main__":
    # Instantiate the custom dataset
    start_time_create_dataset = time.time() 
    dataset = GeneExpressionDataset(k1=2**16, k2=2**16)
    end_time_create_dataset = time.time() 
    print("dataset creation: ", end_time_create_dataset-start_time_create_dataset)    

    # Predefined indexes for train, validation, and test sets
    train_indexes = dataset.get_train_indexes()
    val_indexes = dataset.get_val_indexes()
    test_indexes = dataset.get_test_indexes()
    # Create DataLoader instances for train, validation, and test sets
    batch_size = 1

    # Create Subset instances using the predefined indexes
    train_subset = Subset(dataset, train_indexes)
    val_subset = Subset(dataset, val_indexes)
    test_subset = Subset(dataset, test_indexes)

    train_loader = DataLoader(Subset(dataset, train_indexes), batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=True, num_workers=0)
    val_loader = DataLoader(Subset(dataset, val_indexes), batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)
    test_loader = DataLoader(Subset(dataset, test_indexes), batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)

    sample = dataset.__getitem__(0)
   
