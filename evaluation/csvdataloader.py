from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, get_worker_info
import logging
import pandas as pd
from PIL import Image
from transformers import BioGptTokenizer


class CsvDataset(Dataset):
    def __init__(self, input_filename, transforms, img_key, caption_key, sep="\t", tokenizer=None, data_dir=""):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename, sep=sep)

        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        self.transforms = transforms
        logging.debug('Done loading data.')

        self.tokenize = tokenizer
        self.data_dir = data_dir

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        img = Image.open(self.data_dir+'/'+str(self.images[idx])).convert('RGB')
        images = self.transforms(img)
        texts = str(self.captions[idx])
        return images, texts
    
