import ast
import json
import logging
import math
import os
import random
import sys
import braceexpand
from dataclasses import dataclass
from multiprocessing import Value

try:
    from .get_shards import get_shards
except ImportError:
    get_shards = None

import numpy as np
import pandas as pd
import torch
import torchvision.datasets as datasets
import webdataset as wds
try:
    import wids
except ImportError:
    wids = None
from PIL import Image
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, get_worker_info
from torch.utils.data.distributed import DistributedSampler
from webdataset.filters import _shuffle
from webdataset.tariterators import base_plus_ext, url_opener, tar_file_expander, valid_sample


def resolve_csv_image_path(prefix, value):
    """Resolve one CSV image value without embedding the dataset root in the CSV."""
    value = os.path.expanduser(str(value))
    if os.path.isabs(value) or not prefix:
        return value
    return os.path.join(os.path.expanduser(str(prefix)), value)
try:
    from .repetition_shuffler import RepetitionDistributedSampler
except ImportError:
    RepetitionDistributedSampler = None

from transformers import BertTokenizer, BioGptTokenizer
import torch.nn.functional as F
import h5py
import numpy as np

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

from PIL import PngImagePlugin
PngImagePlugin.MAX_TEXT_CHUNK = 10485760
from PIL import Image
Image.MAX_IMAGE_PIXELS = 1000000000 

# a global variable to store the context_length
global_context_length = 128

def set_global_context_length(context_length):
    global global_context_length
    global_context_length = context_length
    

class CsvDataset(Dataset):
    def __init__(self, input_filename, transforms, img_key, caption_key, sep="\t", tokenizer=None, return_index=False, df=None, suffix=None):
        logging.debug(f'Loading csv data from {input_filename}.')
        if df is None:
            df = pd.read_csv(input_filename, sep=sep)

        if suffix is None:
            self.suffix = ''
        else:
            self.suffix = suffix

        self.df = df
        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        if return_index:
            self.indexes = df.index.tolist()
        self.return_index = return_index
        self.transforms = transforms
        self.return_index = return_index
        logging.debug('Done loading data.')
        self.is_biogpt = isinstance(tokenizer, BioGptTokenizer)

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        images = self.transforms(Image.open(resolve_csv_image_path(self.suffix, self.images[idx])))
        if self.is_biogpt:
            texts = self.tokenize([str(self.captions[idx])], return_tensors='pt').input_ids[0]
        else:
            texts = self.tokenize([str(self.captions[idx])])[0]
        if self.return_index:
            return images, texts, self.indexes[idx]
        return images, texts
    

class CsvDatasetWithConcepts(Dataset):
    def __init__(self, input_filename, transforms, img_key, caption_key, sep="\t", tokenizer=None, return_index=False, df=None, suffix=None, concepts_dict=None, concepts_id_prob=None, concept_txt_prob=0.5, concept_txt_decay=0.,
    decay_mode='exponential'):
        logging.debug(f'Loading csv data from {input_filename}.')
        assert concepts_dict is not None, "concepts_dict must be provided"
        assert concepts_id_prob is not None, "concepts_id_prob must be provided"
        self.concepts_dict = concepts_dict # like: {0: ["concept description 1", "concept description 2", ...], 1: [...], ...}
        self.concepts_id_prob = concepts_id_prob # is a tuple of (concepts_top_id_matrix, concept_top_prob_matrix)
        self.concept_txt_prob = concept_txt_prob
        self.concept_txt_prob_0 = concept_txt_prob
        self.decay_steps = 0
        if df is None:
            df = pd.read_csv(input_filename, sep=sep)

        if suffix is None:
            self.suffix = ''
        else:
            self.suffix = suffix

        self.df = df
        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        if return_index:
            self.indexes = df.index.tolist()
        self.transforms = transforms
        self.return_index = return_index
        logging.debug('Done loading data.')
        self.is_biogpt = isinstance(tokenizer, BioGptTokenizer)

        self.tokenize = tokenizer
        self.concept_txt_decay = concept_txt_decay
        self.decay_mode = decay_mode # ['exponential', 'linear', 'cosine', 'none']

    def __len__(self):
        return len(self.captions)

    def decay_txt_prob(self):
        self.decay_steps += 1
        # ['exponential', 'linear', 'cosine', 'none']
        if self.decay_mode == 'exponential':
            self.concept_txt_prob = (1-self.concept_txt_decay)*self.concept_txt_prob
        elif self.decay_mode == 'linear':
            self.concept_txt_prob = max(0, self.concept_txt_prob - self.concept_txt_decay)
        elif self.decay_mode == 'cosine':
            # cosine weight decay
            self.concept_txt_prob = self.concept_txt_prob * 0.5 * (1 + np.cos(np.pi * self.decay_steps / 1000))
        elif self.decay_mode == 'none':
            pass            
        # do we need a temperature to adjust softmax of the top5 concept text probs during training?

    def reset_txt_prob(self, mode="reset"):
        if mode == "reset":
            self.concept_txt_prob = self.concept_txt_prob_0
        elif mode == "clear":
            self.concept_txt_prob = 0
        self.decay_steps = 0

    def __getitem__(self, idx):
        images = self.transforms(Image.open(resolve_csv_image_path(self.suffix, self.images[idx])))
        if np.random.rand() < self.concept_txt_prob:
            if self.is_biogpt:
                texts = self.tokenize([str(self.captions[idx])], return_tensors='pt').input_ids[0]
            else:
                texts = self.tokenize([str(self.captions[idx])])[0]
        else:
            # first retrieve the concept ids for the index
            concept_ids = self.concepts_id_prob[0][idx]
            concept_id_prob = self.concepts_id_prob[1][idx]
            # randomly choose a concept id based on the concept_id_prob
            concept_id = np.random.choice(concept_ids, p=concept_id_prob)
            # randomly choose a concept description based on the concept_id
            concept_desc = self.concepts_dict[str(concept_id)][np.random.randint(0, len(self.concepts_dict[str(concept_id)]))]
            if self.is_biogpt:
                texts = self.tokenize([concept_desc], return_tensors='pt').input_ids[0]
            else:
                texts = self.tokenize([concept_desc])[0]
        if self.return_index:
            return images, texts, self.indexes[idx]
        return images, texts


class CsvDatasetConText(Dataset):
    def __init__(self, input_filename, transforms, img_key, 
                 caption_key, sep="\t", tokenizer=None, suffix=None, # original args needed
                 data_concept_pos_ids=None, concepts_dict=None, expected_k=3,
    ):
        logging.debug(f'Loading csv data from {input_filename}.')
        assert concepts_dict is not None, "concepts_dict must be provided"
        self.concepts_dict = concepts_dict # like: {0: ["concept description 1", "concept description 2", ...], 1: [...], ...}
        self.data_concept_pos_ids = data_concept_pos_ids

        df = pd.read_csv(input_filename, sep=sep)

        if suffix is None:
            self.suffix = ''
        else:
            self.suffix = suffix

        self.df = df
        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        if len(self.data_concept_pos_ids) != len(self.captions):
            raise ValueError(
                "Top-K concept rows must match the number of training CSV rows"
            )
        if getattr(self.data_concept_pos_ids, "ndim", 0) != 2 or self.data_concept_pos_ids.shape[1] == 0:
            raise ValueError("Top-K concept ids must be a non-empty N x K matrix")
        if self.data_concept_pos_ids.shape[1] != expected_k:
            raise ValueError(
                f"Expected K={expected_k} concepts, got K={self.data_concept_pos_ids.shape[1]}"
            )
        self.transforms = transforms
        logging.debug('Done loading data.')
        self.is_biogpt = isinstance(tokenizer, BioGptTokenizer)

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        images = self.transforms(Image.open(resolve_csv_image_path(self.suffix, self.images[idx])))
        # first read original caption
        if self.is_biogpt:
            texts = self.tokenize([str(self.captions[idx])], return_tensors='pt').input_ids[0]
        else:
            texts = self.tokenize([str(self.captions[idx])])[0]
        # Pivot samples one narration occurrence for every retrieved concept.  A
        # batch therefore contains B*K ontology texts, rather than one positive
        # and one artificial negative per image.
        concept_ids = torch.as_tensor(self.data_concept_pos_ids[idx], dtype=torch.long)
        descriptions = []
        for concept_id in concept_ids.tolist():
            narrations = self.concepts_dict[str(concept_id)]
            if not narrations:
                raise ValueError(f"Concept {concept_id} has no narration")
            descriptions.append(narrations[np.random.randint(0, len(narrations))])
        if self.is_biogpt:
            concept_texts = self.tokenize(descriptions, return_tensors='pt').input_ids
        else:
            concept_texts = self.tokenize(descriptions)
        return images, texts, concept_texts, concept_ids
                
    

class CsvDatasetConText3(Dataset):
    def __init__(self, input_filename, transforms, img_key, 
                 caption_key, sep="\t", tokenizer=None, suffix=None, # original args needed
                 data_concept_pos_ids=None, data_concept_neg_ids=None, concepts_dict=None, 
                 n_top=5, n_bottom=5
    ):
        logging.debug(f'Loading csv data from {input_filename}.')
        assert concepts_dict is not None, "concepts_dict must be provided"
        self.concepts_dict = concepts_dict # like: {0: ["concept description 1", "concept description 2", ...], 1: [...], ...}
        self.data_concept_pos_ids, self.data_concept_neg_ids = data_concept_pos_ids, data_concept_neg_ids

        df = pd.read_csv(input_filename, sep=sep)

        if suffix is None:
            self.suffix = ''
        else:
            self.suffix = suffix

        self.df = df
        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        self.transforms = transforms
        logging.debug('Done loading data.')
        self.is_biogpt = isinstance(tokenizer, BioGptTokenizer)
        self.n_top = n_top
        self.n_bottom = n_bottom

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        images = self.transforms(Image.open(resolve_csv_image_path(self.suffix, self.images[idx])))
        # first read original caption
        if self.is_biogpt:
            texts = self.tokenize([str(self.captions[idx])], return_tensors='pt').input_ids[0]
        else:
            texts = self.tokenize([str(self.captions[idx])])[0]
        if self.n_bottom == 0 and self.n_top == 0:
            return images, texts, None, None, None, None
        # then find ids for positive and negative concepts for the queried data idx
        # in size (1, n) tensor
        concept_pos_ids = torch.tensor(self.data_concept_pos_ids[idx][len(self.data_concept_pos_ids[idx])-self.n_top-1:], dtype=torch.long)
        concept_neg_ids = torch.tensor(self.data_concept_neg_ids[idx][:self.n_bottom], dtype=torch.long)
        # then random select a concept id from the positive concept ids, also random select a concept id from the negative concept ids
        # concept_pos_id = int(concept_pos_ids[np.random.randint(0, len(concept_pos_ids))])
        if self.n_top > 0:
            concept_pos_id = int(concept_pos_ids[np.random.randint(0, len(concept_pos_ids))])
            concept_pos_desc = self.concepts_dict[str(concept_pos_id)][np.random.randint(0, len(self.concepts_dict[str(concept_pos_id)]))]
            if self.is_biogpt:
                concept_pos_texts = self.tokenize([concept_pos_desc], return_tensors='pt').input_ids[0]
            else:
                concept_pos_texts = self.tokenize([concept_pos_desc])[0]
        if self.n_bottom > 0:
            concept_neg_id = int(concept_neg_ids[np.random.randint(0, len(concept_neg_ids))])
            # then random select a concept description from the concept dict based on the concept id
            concept_neg_desc = self.concepts_dict[str(concept_neg_id)][np.random.randint(0, len(self.concepts_dict[str(concept_neg_id)]))]
            # then tokenize the concept description
            if self.is_biogpt:
                concept_neg_texts = self.tokenize([concept_neg_desc], return_tensors='pt').input_ids[0]
            else:
                concept_neg_texts = self.tokenize([concept_neg_desc])[0]
        if self.n_bottom > 0:
            if self.n_top > 0:
                concept_texts = torch.stack([concept_pos_texts, concept_neg_texts])
                concept_ids = torch.tensor([concept_pos_id, concept_neg_id], dtype=torch.long)
                return images, texts, concept_texts, concept_ids, concept_pos_ids, concept_neg_ids
            else:
                return images, texts, concept_neg_texts, concept_neg_id, None, concept_neg_ids
        else:
            return images, texts, concept_pos_texts, concept_pos_id, concept_pos_ids, None


class JsonDataset(Dataset):
    def __init__(self, input_filename, transforms, tokenizer=None):
        logging.debug(f'Loading json data from {input_filename}.')
        with open(input_filename, 'r') as f:
            data = json.load(f)

        self.dicts = data
        self.captions = list(self.dicts.keys())
        self.transforms = transforms
        logging.debug('Done loading data.')

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        caption = str(self.captions[idx])
        texts = self.tokenize([caption])[0]
        # random choose an image from the list in the dicts
        pic = np.random.choice(self.dicts[caption])
        images = self.transforms(Image.open(str(pic)))
        return images, texts


class CsvDatasetBert(Dataset):
    def __init__(self, input_filename, transforms, img_key, caption_key, sep="\t", tokenizer=None, suffix=None):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename, sep=sep)

        if suffix is None:
            self.suffix = ""
        else:
            self.suffix = suffix

        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        self.transforms = transforms
        logging.debug('Done loading data.')

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        images = self.transforms(Image.open(resolve_csv_image_path(self.suffix, self.images[idx])))
        texts = self.tokenize([str(self.captions[idx])], return_tensors='pt', padding=True)['input_ids'][0]
        return images, texts


class SharedEpoch:
    def __init__(self, epoch: int = 0):
        self.shared_epoch = Value('i', epoch)

    def set_value(self, epoch):
        self.shared_epoch.value = epoch

    def get_value(self):
        return self.shared_epoch.value


@dataclass
class DataInfo:
    dataloader: DataLoader
    sampler: DistributedSampler = None
    shared_epoch: SharedEpoch = None

    def set_epoch(self, epoch):
        if self.shared_epoch is not None:
            self.shared_epoch.set_value(epoch)
        if self.sampler is not None and isinstance(self.sampler, DistributedSampler):
            self.sampler.set_epoch(epoch)


def expand_urls(urls, weights=None):
    if weights is None:
        expanded_urls = wds.shardlists.expand_urls(urls)
        return expanded_urls, None
    if isinstance(urls, str):
        urllist = urls.split("::")
        weights = weights.split('::')
        assert len(weights) == len(urllist),\
            f"Expected the number of data components ({len(urllist)}) and weights({len(weights)}) to match."
        weights = [float(weight) for weight in weights]
        all_urls, all_weights = [], []
        for url, weight in zip(urllist, weights):
            expanded_url = list(braceexpand.braceexpand(url))
            expanded_weights = [weight for _ in expanded_url]
            all_urls.extend(expanded_url)
            all_weights.extend(expanded_weights)
        return all_urls, all_weights
    else:
        all_urls = list(urls)
        return all_urls, weights


def get_dataset_size(shards):
    shards_list, _ = expand_urls(shards)
    dir_path = os.path.dirname(shards_list[0])
    sizes_filename = os.path.join(dir_path, 'sizes.json')
    len_filename = os.path.join(dir_path, '__len__')
    if os.path.exists(sizes_filename):
        sizes = json.load(open(sizes_filename, 'r'))
        total_size = sum([int(sizes[os.path.basename(shard)]) for shard in shards_list])
    elif os.path.exists(len_filename):
        # FIXME this used to be eval(open(...)) but that seemed rather unsafe
        total_size = ast.literal_eval(open(len_filename, 'r').read())
    else:
        total_size = None  # num samples undefined
        # some common dataset sizes (at time of authors last download)
        # CC3M (train): 2905954
        # CC12M: 10968539
        # LAION-400M: 407332084
        # LAION-2B (english): 2170337258
    num_shards = len(shards_list)
    return total_size, num_shards


def get_imagenet(args, preprocess_fns, split):
    assert split in ["train", "val", "v2"]
    is_train = split == "train"
    preprocess_train, preprocess_val = preprocess_fns

    if split == "v2":
        from imagenetv2_pytorch import ImageNetV2Dataset
        dataset = ImageNetV2Dataset(location=args.imagenet_v2, transform=preprocess_val)
    else:
        if is_train:
            data_path = args.imagenet_train
            preprocess_fn = preprocess_train
        else:
            data_path = args.imagenet_val
            preprocess_fn = preprocess_val
        assert data_path

        dataset = datasets.ImageFolder(data_path, transform=preprocess_fn)

    if is_train:
        idxs = np.zeros(len(dataset.targets))
        target_array = np.array(dataset.targets)
        k = 50
        for c in range(1000):
            m = target_array == c
            n = len(idxs[m])
            arr = np.zeros(n)
            arr[:k] = 1
            np.random.shuffle(arr)
            idxs[m] = arr

        idxs = idxs.astype('int')
        sampler = SubsetRandomSampler(np.where(idxs)[0])
    else:
        sampler = None

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        sampler=sampler,
    )

    return DataInfo(dataloader=dataloader, sampler=sampler)


def count_samples(dataloader):
    os.environ["WDS_EPOCH"] = "0"
    n_elements, n_batches = 0, 0
    for images, texts in dataloader:
        n_batches += 1
        n_elements += len(images)
        assert len(images) == len(texts)
    return n_elements, n_batches


def filter_no_caption_or_no_image(sample):
    has_caption = ('txt' in sample)
    has_image = ('png' in sample or 'jpg' in sample or 'jpeg' in sample or 'webp' in sample)
    return has_caption and has_image


def log_and_continue(exn):
    """Call in an exception handler to ignore any exception, issue a warning, and continue."""
    logging.warning(f'Handling webdataset error ({repr(exn)}). Ignoring.')
    return True


def group_by_keys_nothrow(data, keys=base_plus_ext, lcase=True, suffixes=None, handler=None):
    """Return function over iterator that groups key, value pairs into samples.

    :param keys: function that splits the key into key and extension (base_plus_ext)
    :param lcase: convert suffixes to lower case (Default value = True)
    """
    current_sample = None
    for filesample in data:
        assert isinstance(filesample, dict)
        fname, value = filesample["fname"], filesample["data"]
        prefix, suffix = keys(fname)
        if prefix is None:
            continue
        if lcase:
            suffix = suffix.lower()
        # FIXME webdataset version throws if suffix in current_sample, but we have a potential for
        #  this happening in the current LAION400m dataset if a tar ends with same prefix as the next
        #  begins, rare, but can happen since prefix aren't unique across tar files in that dataset
        if current_sample is None or prefix != current_sample["__key__"] or suffix in current_sample:
            if valid_sample(current_sample):
                yield current_sample
            current_sample = dict(__key__=prefix, __url__=filesample["__url__"])
        if suffixes is None or suffix in suffixes:
            current_sample[suffix] = value
    if valid_sample(current_sample):
        yield current_sample


def tarfile_to_samples_nothrow(src, handler=log_and_continue):
    # NOTE this is a re-impl of the webdataset impl with group_by_keys that doesn't throw
    streams = url_opener(src, handler=handler)
    files = tar_file_expander(streams, handler=handler)
    samples = group_by_keys_nothrow(files, handler=handler)
    return samples


def pytorch_worker_seed(increment=0):
    """get dataloader worker seed from pytorch"""
    worker_info = get_worker_info()
    if worker_info is not None:
        # favour using the seed already created for pytorch dataloader workers if it exists
        seed = worker_info.seed
        if increment:
            # space out seed increments so they can't overlap across workers in different iterations
            seed += increment * max(1, worker_info.num_workers)
        return seed
    # fallback to wds rank based seed
    return wds.utils.pytorch_worker_seed()


_SHARD_SHUFFLE_SIZE = 2000
_SHARD_SHUFFLE_INITIAL = 500
_SAMPLE_SHUFFLE_SIZE = 5000
_SAMPLE_SHUFFLE_INITIAL = 1000


class detshuffle2(wds.PipelineStage):
    def __init__(
            self,
            bufsize=1000,
            initial=100,
            seed=0,
            epoch=-1,
    ):
        self.bufsize = bufsize
        self.initial = initial
        self.seed = seed
        self.epoch = epoch

    def run(self, src):
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
            # situation as different workers may wrap at different times (or not at all).
            self.epoch += 1
            epoch = self.epoch
        rng = random.Random()
        if self.seed < 0:
            # If seed is negative, we use the worker's seed, this will be different across all nodes/workers
            seed = pytorch_worker_seed(epoch)
        else:
            # This seed to be deterministic AND the same across all nodes/workers in each epoch
            seed = self.seed + epoch
        rng.seed(seed)
        return _shuffle(src, self.bufsize, self.initial, rng)


class ResampledShards2(IterableDataset):
    """An iterable dataset yielding a list of urls."""

    def __init__(
        self,
        urls,
        weights=None,
        nshards=sys.maxsize,
        worker_seed=None,
        deterministic=False,
        epoch=-1,
    ):
        """Sample shards from the shard list with replacement.

        :param urls: a list of URLs as a Python list or brace notation string
        """
        super().__init__()
        urls, weights = expand_urls(urls, weights)
        self.urls = urls
        self.weights = weights
        if self.weights is not None:
            assert len(self.urls) == len(self.weights),\
                f"Number of urls {len(self.urls)} and weights {len(self.weights)} should match."
        assert isinstance(self.urls[0], str)
        self.nshards = nshards
        self.rng = random.Random()
        self.worker_seed = worker_seed
        self.deterministic = deterministic
        self.epoch = epoch

    def __iter__(self):
        """Return an iterator over the shards."""
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
            # situation as different workers may wrap at different times (or not at all).
            self.epoch += 1
            epoch = self.epoch
        if self.deterministic:
            # reset seed w/ epoch if deterministic
            if self.worker_seed is None:
                # pytorch worker seed should be deterministic due to being init by arg.seed + rank + worker id
                seed = pytorch_worker_seed(epoch)
            else:
                seed = self.worker_seed() + epoch
            self.rng.seed(seed)
        for _ in range(self.nshards):
            if self.weights is None:
                yield dict(url=self.rng.choice(self.urls))
            else:
                yield dict(url=self.rng.choices(self.urls, weights=self.weights, k=1)[0])


def get_wds_dataset(args, preprocess_img, is_train, epoch=0, floor=False, tokenizer=None, return_index=False):
    input_shards = args.train_data if is_train else args.val_data
    assert input_shards is not None
    # if args.train_data is a directory, get all the tar files in the directory
    try:
        if os.path.isdir(input_shards):
            input_shards = get_shards(input_shards)
    except Exception as e:
        pass
    resampled = getattr(args, 'dataset_resampled', False) and is_train

    num_shards = None
    if is_train:
        if args.train_num_samples is not None:
            num_samples = args.train_num_samples
        else:
            num_samples, num_shards = get_dataset_size(input_shards)
            if not num_samples:
                raise RuntimeError(
                    'Currently, the number of dataset samples must be specified for the training dataset. '
                    'Please specify it via `--train-num-samples` if no dataset length info is present.')
    else:
        # Eval will just exhaust the iterator if the size is not specified.
        num_samples = args.val_num_samples or 0 

    shared_epoch = SharedEpoch(epoch=epoch)  # create a shared epoch store to sync epoch to dataloader worker proc

    if is_train and args.train_data_upsampling_factors is not None:
        assert resampled, "--train_data_upsampling_factors is only supported when sampling with replacement (with --dataset-resampled)."
    
    if resampled:
        pipeline = [ResampledShards2(
            input_shards,
            weights=args.train_data_upsampling_factors,
            deterministic=True,
            epoch=shared_epoch,
        )]
    else:
        pipeline = [wds.SimpleShardList(input_shards)]

    # at this point we have an iterator over all the shards
    if is_train:
        if not resampled:
            pipeline.extend([
                detshuffle2(
                    bufsize=_SHARD_SHUFFLE_SIZE,
                    initial=_SHARD_SHUFFLE_INITIAL,
                    seed=args.seed,
                    epoch=shared_epoch,
                ),
                wds.split_by_node,
                wds.split_by_worker,
            ])
        pipeline.extend([
            # at this point, we have an iterator over the shards assigned to each worker at each node
            tarfile_to_samples_nothrow,  # wds.tarfile_to_samples(handler=log_and_continue),
            wds.shuffle(
                bufsize=_SAMPLE_SHUFFLE_SIZE,
                initial=_SAMPLE_SHUFFLE_INITIAL,
            ),
        ])
    else:
        pipeline.extend([
            wds.split_by_worker,
            # at this point, we have an iterator over the shards assigned to each worker
            wds.tarfile_to_samples(handler=log_and_continue),
        ])
    pipeline.extend([
        wds.select(filter_no_caption_or_no_image),
        wds.decode("pilrgb", handler=log_and_continue),
        wds.rename(image="jpg;png;jpeg;webp", text="txt"),
        wds.map_dict(image=preprocess_img, text=lambda text: tokenizer(text)[0]),
        wds.to_tuple("image", "text"),
        wds.batched(args.batch_size, partial=not is_train)
    ])

    dataset = wds.DataPipeline(*pipeline)

    if is_train:
        if not resampled:
            num_shards = num_shards or len(expand_urls(input_shards)[0])
            assert num_shards >= args.workers * args.world_size, 'number of shards must be >= total workers'
        # roll over and repeat a few samples to get same number of full batches on each node
        round_fn = math.floor if floor else math.ceil
        global_batch_size = args.batch_size * args.world_size
        num_batches = round_fn(num_samples / global_batch_size)
        num_workers = max(1, args.workers)
        num_worker_batches = round_fn(num_batches / num_workers)  # per dataloader worker
        num_batches = num_worker_batches * num_workers
        num_samples = num_batches * global_batch_size
        dataset = dataset.with_epoch(num_worker_batches)  # each worker is iterating over this
    else:
        # last batches are partial, eval is done on single (master) node
        num_batches = math.ceil(num_samples / args.batch_size)

    dataloader = wds.WebLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )

    # FIXME not clear which approach is better, with_epoch before vs after dataloader?
    # hoping to resolve via (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI)
    # if is_train:
    #     # roll over and repeat a few samples to get same number of full batches on each node
    #     global_batch_size = args.batch_size * args.world_size
    #     num_batches = math.ceil(num_samples / global_batch_size)
    #     num_workers = max(1, args.workers)
    #     num_batches = math.ceil(num_batches / num_workers) * num_workers
    #     num_samples = num_batches * global_batch_size
    #     dataloader = dataloader.with_epoch(num_batches)
    # else:
    #     # last batches are partial, eval is done on single (master) node
    #     num_batches = math.ceil(num_samples / args.batch_size)

    # Expose dataset size and batch count to the training loop.
    dataloader.num_batches = num_batches
    dataloader.num_samples = num_samples

    return DataInfo(dataloader=dataloader, shared_epoch=shared_epoch)


def make_dataloader_wids(dataset, batch_size, shuffle=True, num_workers=4, is_dist_sampler=False):
    # sampler = wids.DistributedChunkedSampler(dataset, chunksize=1000, shuffle=shuffle) # no support for DistributedChunkedSampler
    sampler = DistributedSampler(dataset) if is_dist_sampler else None
    dataloader = DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers
    )
    return dataloader


def get_wids_dataset(args, preprocess_img, is_train, epoch=0, floor=False, tokenizer=None, return_index=False):
    if wids is None:
        raise RuntimeError("WIDS datasets require the optional `wids` package")
    input_urls = args.train_data if is_train else args.val_data
    assert input_urls is not None
    # trainset = wids.ShardListDataset(input_urls, cache_dir="./_cache", keep=True)
    # trainset = wids.ShardListDataset(input_urls, localname=(lambda x: os.path.join(args.csv_suffix, x)))
    trainset = wids.ShardListDataset(input_urls, localname=(lambda x: x))
    # print("loaded trainset in get_wids_dataset", input_urls)
    # print("len:", len(trainset))
    # print(trainset)
    # print(trainset[0])
    # print(trainset[1])
    # exit()
    num_shards = len(trainset.shards)
    num_samples = len(trainset)
    assert num_shards >= args.workers * args.world_size, 'number of shards must be >= total workers'

    shared_epoch = SharedEpoch(epoch=epoch)  # create a shared epoch store to sync epoch to dataloader worker proc

    if is_train and args.train_data_upsampling_factors is not None:
        raise NotImplementedError("train_data_upsampling_factors and resampling is not supported for wids datasets.")
    
    def make_sample(sample):
        # image can be in .jpg;.png;.jpeg;.webp attribute
        # text must in ".txt" attribute
        # if sample not having any of the above, return an empty 2*2 image filled with 0 and transform it
        # similarly, return a tokenized empty string
        image = None
        text = None
        for key in sample:
            if key in ['.jpg', '.png', '.jpeg', '.webp']:
                image = sample[key]
            if key == '.txt':
                text = sample[key]
        if image is None:
            image = Image.new('RGB', (2, 2), (0, 0, 0))
        if text is None:
            text = ''
        image = preprocess_img(image)
        text = tokenizer(text)[0]
        if return_index:
            return image, text, sample['__index__']
        return image, text

    trainset = trainset.add_transform(make_sample)
    global_batch_size = args.batch_size * args.world_size
    num_batches = math.ceil(num_samples / global_batch_size)
    # num_workers = max(1, args.workers)
    # num_worker_batches = math.ceil(num_batches / num_workers)
    # trainset = trainset.with_epoch(num_worker_batches)
    train_dataloader = make_dataloader_wids(trainset, args.batch_size, shuffle=is_train, num_workers=args.workers, is_dist_sampler=args.distributed and is_train)
    train_dataloader.num_batches = num_batches
    train_dataloader.num_samples = num_samples
    return DataInfo(dataloader=train_dataloader, shared_epoch=shared_epoch)


def padding_collate_fn_for_bert_tokenizer(batch):
    images, texts = zip(*batch)
    # max_text_length = 77 # max([text.size(0) for text in texts])
    global global_context_length
    max_text_length = global_context_length
    # max_text_length = 256 # max([text.size(0) for text in texts])
    # pad these texts to the same length
    padded_texts = []
    attention_masks = []
    for text in texts:
        if text.size(0) > max_text_length:
            # padded_text = text[:max_text_length]
            # randomly select a subsequence of the text
            # start = random.randint(0, text.size(0) - max_text_length)
            # use np.random instead of random to ensure the same random sequence across all workers
            start = np.random.randint(0, text.size(0) - max_text_length)
            padded_text = text[start:start + max_text_length]
        else:
            pad_size = max_text_length - text.size(0)
            padded_text = F.pad(text, (pad_size, 0), value=0)  # Left-pad with torch.nn.functional.pad.
            # padded_text = F.pad(text, (0, pad_size), value=0)  # Right-pad with torch.nn.functional.pad.
        padded_texts.append(padded_text)
        # Build the attention mask.
        attention_mask = torch.ones_like(padded_text)
        attention_mask[padded_text == 0] = 0  # Mask padding positions.
        attention_masks.append(attention_mask)
    # Stack the padded text tensors.
    padded_texts = torch.stack(padded_texts)
    attention_masks = torch.stack(attention_masks)
    # use torch.stack to stack the image tensors together
    images = torch.stack(images)
    return images, padded_texts, attention_masks
    # images = torch.utils.data.dataloader.default_collate(images)
    # return images, padded_texts

def padding_collate_fn_for_bert_tokenizer_idxs(batch):
    images, texts, idxs = zip(*batch)
    # max_text_length = 77 # max([text.size(0) for text in texts])
    global global_context_length
    max_text_length = global_context_length
    # max_text_length = 256 # max([text.size(0) for text in texts])
    # pad these texts to the same length
    padded_texts = []
    attention_masks = []
    for text in texts:
        if text.size(0) > max_text_length:
            # padded_text = text[:max_text_length]
            # randomly select a subsequence of the text
            # start = random.randint(0, text.size(0) - max_text_length)
            # use np.random instead of random to ensure the same random sequence across all workers
            start = np.random.randint(0, text.size(0) - max_text_length)
            padded_text = text[start:start + max_text_length]
        else:
            pad_size = max_text_length - text.size(0)
            padded_text = F.pad(text, (pad_size, 0), value=0)  # Left-pad with torch.nn.functional.pad.
            # padded_text = F.pad(text, (0, pad_size), value=0)  # Right-pad with torch.nn.functional.pad.
        padded_texts.append(padded_text)
        # Build the attention mask.
        attention_mask = torch.ones_like(padded_text)
        attention_mask[padded_text == 0] = 0  # Mask padding positions.
        attention_masks.append(attention_mask)
    # Stack the padded text tensors.
    padded_texts = torch.stack(padded_texts)
    attention_masks = torch.stack(attention_masks)
    # use torch.stack to stack the image tensors together
    images = torch.stack(images)
    return images, padded_texts, attention_masks, idxs
    # images = torch.utils.data.dataloader.default_collate(images)
    # return images, padded_texts


def padding_collate_fn_for_biogpt_tokenizer(batch):
    images, texts = zip(*batch)
    # max_text_length = 77 # max([text.size(0) for text in texts])
    global global_context_length
    max_text_length = global_context_length
    # pad these texts to the same length
    padded_texts = []
    for text in texts:
        if text.size(0) > max_text_length:
            # padded_text = text[:max_text_length]
            # randomly select a subsequence of the text
            # start = random.randint(0, text.size(0) - max_text_length)
            # use np.random instead of random to ensure the same random sequence across all workers
            start = np.random.randint(0, text.size(0) - max_text_length)
            padded_text = text[start:start + max_text_length]
        else:
            pad_size = max_text_length - text.size(0)
            padded_text = F.pad(text, (pad_size, 0), value=1)  # Left-pad with torch.nn.functional.pad.
            # padded_text = F.pad(text, (0, pad_size), value=1)  # Right-pad with torch.nn.functional.pad.
        padded_texts.append(padded_text)
    # Stack the padded text tensors.
    padded_texts = torch.stack(padded_texts)
    # use torch.stack to stack the image tensors together
    images = torch.stack(images)
    return images, padded_texts
    # images = torch.utils.data.dataloader.default_collate(images)
    # return images, padded_texts


def get_json_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    assert input_filename
    dataset = JsonDataset(
        input_filename,
        preprocess_fn,
        tokenizer=tokenizer
    )
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def load_concepts_id_prob(concepts_id_prob_file):
    # via h5
    with h5py.File(concepts_id_prob_file, 'r') as f:
        concepts_id_prob = (f['class_top_5_ids'][:,:], f['class_top_5_probs'][:,:])
    # print(concepts_id_prob[0].shape, concepts_id_prob[1].shape)
    return concepts_id_prob


def load_concept_ids(concept_ids_file):
    # via h5
    with h5py.File(concept_ids_file, 'r') as f:
        top_key = 'class_top_k_ids' if 'class_top_k_ids' in f else 'class_top_5_ids'
        data_concept_pos_ids = f[top_key][:]
    return data_concept_pos_ids


def get_csv_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None, return_index=False):
    input_filename = args.train_data if is_train else args.val_data
    assert input_filename
    # if tokenizer is a BertTokenizer, then use CsvDatasetBert
    if isinstance(tokenizer, BertTokenizer):
        logging.debug(f'BertTokenizer Dataset: Loading csv data from {input_filename}.')
        dataset = CsvDatasetBert(
            input_filename,
            preprocess_fn,
            img_key=args.csv_img_key,
            caption_key=args.csv_caption_key,
            sep=args.csv_separator,
            tokenizer=tokenizer,
            return_index=return_index,
            suffix=args.csv_suffix
        )
    else:
        # if train-with-concept-texts
        if args.train_with_concept_texts:
            # load the concepts id and prob 
            concepts_id_prob = load_concepts_id_prob(args.desc_prob_h5)
            with open(args.concepts_json, 'r') as f:
                concepts_dict = json.load(f)
            # create a CsvDatasetWithConcepts instance
            dataset = CsvDatasetWithConcepts(
                input_filename,
                preprocess_fn,
                img_key=args.csv_img_key,
                caption_key=args.csv_caption_key,
                sep=args.csv_separator,
                tokenizer=tokenizer,
                return_index=return_index,
                suffix=args.csv_suffix,
                concepts_id_prob=concepts_id_prob,
                concepts_dict=concepts_dict,
                concept_txt_decay=args.alpha_beta_decay,
                decay_mode=args.decay_mode,
            )
            logging.info(f"Dataset Builder: Loaded concepts id and prob from {args.desc_prob_h5} and concepts dict from {args.concepts_json}.")
        elif args.pivot and is_train:
            # load the concepts id
            data_concept_pos_ids = load_concept_ids(args.concept_pos_neg_ids)
            with open(args.concepts_json, 'r') as f:
                concepts_dict = json.load(f)
            # create a CsvDatasetConText instance
            dataset = CsvDatasetConText(
                input_filename,
                preprocess_fn,
                img_key=args.csv_img_key,
                caption_key=args.csv_caption_key,
                sep=args.csv_separator,
                tokenizer=tokenizer,
                suffix=args.csv_suffix,
                data_concept_pos_ids=data_concept_pos_ids,
                concepts_dict=concepts_dict,
                expected_k=args.pivot_k,
            )
        else:
            dataset = CsvDataset(
                input_filename,
                preprocess_fn,
                img_key=args.csv_img_key,
                caption_key=args.csv_caption_key,
                sep=args.csv_separator,
                tokenizer=tokenizer,
                return_index=return_index,
                suffix=args.csv_suffix
            )
    num_samples = len(dataset)
    if args.with_repetition:
        if RepetitionDistributedSampler is None:
            raise RuntimeError(
                "--with-repetition requires training/repetition_shuffler.py, "
                "which is not included in this submission"
            )
        # load repeat pattern from csv file
        repeat_pattern = pd.read_csv(input_filename, sep=args.csv_separator)[args.csv_repeat_pattern_key].tolist()
        # repeat_pattern to int and to np
        repeat_pattern = np.array(repeat_pattern, dtype=int)
        # create a RepetitionShuffler instance
        sampler = RepetitionDistributedSampler(dataset, repetition_pattern=repeat_pattern, real_batch_size=args.batch_size, seed=args.seed) if args.distributed and is_train else None
    else:
        sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None
    if isinstance(tokenizer, BioGptTokenizer):
        collate = padding_collate_fn_for_biogpt_tokenizer
    elif isinstance(tokenizer, BertTokenizer):
        collate = padding_collate_fn_for_bert_tokenizer
    else:
        collate = None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
        collate_fn=collate
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


class SyntheticDataset(Dataset):

    def __init__(
            self,
            transform=None,
            image_size=(224, 224),
            caption="Dummy caption",
            dataset_size=100,
            tokenizer=None,
    ):
        self.transform = transform
        self.image_size = image_size
        self.caption = caption
        self.image = Image.new('RGB', image_size)
        self.dataset_size = dataset_size

        self.preprocess_txt = lambda text: tokenizer(text)[0]

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        if self.transform is not None:
            image = self.transform(self.image)
        return image, self.preprocess_txt(self.caption)


def get_synthetic_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    image_size = preprocess_fn.transforms[0].size
    dataset = SyntheticDataset(
        transform=preprocess_fn, image_size=image_size, dataset_size=args.train_num_samples, tokenizer=tokenizer)
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_dataset_fn(data_path, dataset_type):
    if dataset_type == "webdataset":
        return get_wds_dataset
    elif dataset_type == "csv":
        return get_csv_dataset
    elif dataset_type == "json":
        return get_json_dataset
    elif dataset_type == "synthetic":
        return get_synthetic_dataset
    elif dataset_type == "wids":
        return get_wids_dataset
    elif dataset_type == "auto":
        ext = data_path.split('.')[-1]
        if ext in ['csv', 'tsv']:
            return get_csv_dataset
        elif ext in ['tar']:
            return get_wds_dataset
        else:
            raise ValueError(
                f"Tried to figure out dataset type, but failed for extension {ext}.")
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")
    

def get_data(args, preprocess_fns, epoch=0, tokenizer=None, return_idxs=False):
    preprocess_train, preprocess_val = preprocess_fns
    data = {}

    if args.train_data or args.dataset_type == "synthetic":
        data["train"] = get_dataset_fn(args.train_data, args.dataset_type)(
            args, preprocess_train, is_train=True, epoch=epoch, tokenizer=tokenizer, return_index=return_idxs)

    if args.val_data:
        data["val"] = get_dataset_fn(args.val_data, args.dataset_type)(
            args, preprocess_val, is_train=False, tokenizer=tokenizer)

    if args.imagenet_val is not None:
        data["imagenet-val"] = get_imagenet(args, preprocess_fns, "val")

    if args.imagenet_v2 is not None:
        data["imagenet-v2"] = get_imagenet(args, preprocess_fns, "v2")

    return data
