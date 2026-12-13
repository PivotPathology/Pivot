from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, get_worker_info
import logging
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F
from PIL import PngImagePlugin
PngImagePlugin.MAX_TEXT_CHUNK = 1000000000
from PIL import Image
Image.MAX_IMAGE_PIXELS = 1000000000 

def padding_collate_fn_for_bert_tokenizer(batch):
    texts, idxs = zip(*batch)
    max_text_length = max([text.size(-1) for text in texts])
    max_text_length = min(max_text_length, 256)
    padded_texts = []
    attention_masks = []
    for text in texts:
        if text.size(0) > max_text_length:
            padded_text = text[:max_text_length]
        else:
            pad_size = max_text_length - text.size(0)
            # KEP expects left-padded token sequences.
            padded_text = F.pad(text, (pad_size, 0), value=0)
        padded_texts.append(padded_text)
        attention_mask = torch.ones_like(padded_text)
        if text.size(0) < max_text_length:
            attention_mask[padded_text == 0] = 0
        attention_masks.append(attention_mask)
    padded_texts = torch.stack(padded_texts)
    attention_masks = torch.stack(attention_masks)
    return padded_texts, attention_masks, idxs


class CsvDataset(Dataset):
    def __init__(self, input_filename, caption_key, sep=",", tokenizer=None):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename, sep=sep)

        self.captions = df[caption_key].tolist()
        logging.debug('Done loading data.')

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        texts = self.tokenize([str(self.captions[idx])], return_tensors='pt', padding=True)['input_ids'][0]
        return texts, idx
    

class CsvDatasetBert(Dataset):
    def __init__(self, input_filename, caption_key, sep=",", tokenizer=None):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename, sep=sep)

        self.captions = df[caption_key].tolist()
        logging.debug('Done loading data.')

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        texts, attm = self.tokenize([str(self.captions[idx])], return_tensors='pt', padding=True)['input_ids'][0]
        return texts, attm, idx
    

class CsvDataset0(Dataset):
    def __init__(self, input_filename, img_key, caption_key, sep=",", tokenizer=None, transforms=None, prefix=''):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename, sep=sep)

        self.captions = df[caption_key].tolist()
        self.images = df[img_key].tolist()
        logging.debug('Done loading data.')
        self.transforms = transforms
        self.prefix = prefix

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        images = self.transforms(Image.open(self.prefix+str(self.images[idx])))
        texts = self.tokenize([str(self.captions[idx])])[0]
        return images, texts, idx
    

class CsvDatasetKEP(Dataset):
    def __init__(self, input_filename, caption_key, sep=",", tokenizer=None, prefix=None):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename, sep=sep)

        self.captions = df[caption_key].tolist()
        self.prefix = prefix
        if self.prefix is None:
            self.prefix = ''
        logging.debug('Done loading data.')

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        texts = self.tokenize([str(self.captions[idx])],add_special_tokens=True,max_length=256,pad_to_max_length=True,return_tensors='pt',truncation=True)
        return texts, idx


class CsvDatasetConch(Dataset):
    def __init__(self, input_filename, img_key, caption_key, transforms, prefix='', sep=",", tokenizer=None):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename, sep=sep)

        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        self.transforms = transforms
        logging.debug('Done loading data.')
        self.tokenize = tokenizer
        self.prefix = prefix

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        texts = self.tokenize([str(self.captions[idx])])[0]
        images = self.transforms(Image.open(self.prefix+str(self.images[idx])))
        return images, texts, idx
