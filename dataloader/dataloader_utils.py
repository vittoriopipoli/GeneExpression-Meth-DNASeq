import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, Subset, SequentialSampler, SubsetRandomSampler
import kipoiseq
from kipoiseq import Interval
import pyfaidx
import gzip

uint_dict = {'A': 0,
             'T': 1,
             'C': 2,
             'G': 3,
             'N': 4}

def uint_translate(base):
    return uint_dict[base]

def uint_seq(seq):
    return np.array(np.vectorize(uint_translate)([*seq]), dtype=np.uint8)

def string_to_uint8_array(dna_string):
    # Convert characters using the mapping
    uint8_array = np.array([uint_dict[char] for char in dna_string], dtype=np.uint8)
    return uint8_array    

def string_to_uint8_array(dna_string):
    # Create a numpy array of characters from the string
    char_array = np.array(list(dna_string), dtype='c')

    # Create a vectorized mapping function using numpy.select
    conditions = [
        char_array == b'A', char_array == b'T', 
        char_array == b'C', char_array == b'G', 
        char_array == b'N'
    ]
    choices = [0, 1, 2, 3, 4]  # corresponding uint8 values for A, T, C, G, N

    # Apply the mapping
    uint8_array = np.select(conditions, choices, default=0).astype(np.uint8)

    return uint8_array    

def string_to_uint8_array_custom(dna_string):
    # Convert the string to a NumPy array of ASCII values
    ascii_values = np.frombuffer(dna_string.upper().encode('ascii'), dtype=np.uint8)

    # Initialize the result array with the same shape as ascii_values
    result = np.empty_like(ascii_values, dtype=np.uint8)

    # Map 'A' (65) -> 0, 'T' (84) -> 1, 'C' (67) -> 2, 'G' (71) -> 3, 'N' (78) -> 4
    # Apply the mappings using NumPy's where function
    result[:] = np.where(ascii_values == 65, 0,  # 'A'
                         np.where(ascii_values == 84, 1,  # 'T'
                                  np.where(ascii_values == 67, 2,  # 'C'
                                           np.where(ascii_values == 71, 3,  # 'G'
                                                    np.where(ascii_values == 78, 4, 4)))))  # 'N'
    return result    

def pad_string(sequence, interval, chromosome_length):    
    # Fill truncated values with N's.
    pad_upstream = 'N' * max(-interval.start, 0)
    pad_downstream = 'N' * max(interval.end - chromosome_length, 0)
    final = pad_upstream + sequence + pad_downstream
    return final        
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
class FastaStringExtractor:
    
    def __init__(self, fasta_file):
        self.fasta = pyfaidx.Fasta(fasta_file)
        self._chromosome_sizes = {k: len(v) for k, v in self.fasta.items()}

    def extract(self, interval: Interval, **kwargs) -> str:
        # Truncate interval if it extends beyond the chromosome lengths.
        chromosome_length = self._chromosome_sizes[interval.chrom]
        trimmed_interval = Interval(interval.chrom,
                                    max(interval.start, 0),
                                    min(interval.end, chromosome_length),
                                    )
        # pyfaidx wants a 1-based interval
        sequence = str(self.fasta.get_seq(trimmed_interval.chrom,
                                          trimmed_interval.start+1,
                                          trimmed_interval.stop).seq).upper()
        # sequence = str(self.fasta[trimmed_interval.chrom][trimmed_interval.start:trimmed_interval.stop]).upper()                                          
        
        # Fill truncated values with N's.
        pad_upstream = 'N' * max(-interval.start, 0)
        pad_downstream = 'N' * max(interval.end - chromosome_length, 0)
        final = pad_upstream + sequence + pad_downstream
        print(len(sequence), len(final), trimmed_interval.start, trimmed_interval.stop, trimmed_interval.stop-trimmed_interval.start, chromosome_length)
        return final

    def close(self):
        return self.fasta.close()


def variant_generator(vcf_file, gzipped=False):
  """Yields a kipoiseq.dataclasses.Variant for each row in VCF file."""
  def _open(file):
    return gzip.open(vcf_file, 'rt') if gzipped else open(vcf_file)
    
  with _open(vcf_file) as f:
    for line in f:
      if line.startswith('#'):
        continue
      chrom, pos, id, ref, alt_list = line.split('\t')[:5]
      # Split ALT alleles and return individual variants as output.
      for alt in alt_list.split(','):
        yield kipoiseq.dataclasses.Variant(chrom=chrom, pos=pos,
                                           ref=ref, alt=alt, id=id)


def one_hot_encode(sequence):
  return kipoiseq.transforms.functional.one_hot_dna(sequence).astype(np.float32)

def tokenize(sequence):
  return kipoiseq.transforms.functional.tokenize(sequence, alphabet=['A', 'C', 'G', 'T'], neutral_alphabet=['N'])  


def variant_centered_sequences(vcf_file, sequence_length, gzipped=False,
                               chr_prefix=''):
  seq_extractor = kipoiseq.extractors.VariantSeqExtractor(
    reference_sequence=FastaStringExtractor(fasta_file))

  for variant in variant_generator(vcf_file, gzipped=gzipped):
    interval = Interval(chr_prefix + variant.chrom,
                        variant.pos, variant.pos)
    interval = interval.resize(sequence_length)
    center = interval.center() - interval.start

    reference = seq_extractor.extract(interval, [], anchor=center)
    alternate = seq_extractor.extract(interval, [variant], anchor=center)

    yield {'inputs': {'ref': uint_seq(reference),
                      'alt': uint_seq(alternate)},
           'metadata': {'chrom': chr_prefix + variant.chrom,
                        'pos': variant.pos,
                        'id': variant.id,
                        'ref': variant.ref,
                        'alt': variant.alt}}

def plot_tracks(tracks, interval, height=1.5):
  fig, axes = plt.subplots(len(tracks), 1, figsize=(20, height * len(tracks)), sharex=True)
  for ax, (title, y) in zip(axes, tracks.items()):
    ax.fill_between(np.linspace(interval.start, interval.end, num=len(y)), y)
    ax.set_title(title)
    sns.despine(top=True, right=True, bottom=True)
  ax.set_xlabel(str(interval))
  plt.tight_layout()    