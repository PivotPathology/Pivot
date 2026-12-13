import argparse
import ast


def get_default_params(model_name):
    # Params from paper (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI)
    model_name = model_name.lower()
    if "vit" in model_name:
        return {"lr": 5.0e-4, "beta1": 0.9, "beta2": 0.98, "eps": 1.0e-6}
    else:
        return {"lr": 5.0e-4, "beta1": 0.9, "beta2": 0.999, "eps": 1.0e-8}


class ParseKwargs(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        kw = {}
        for value in values:
            key, value = value.split('=')
            try:
                kw[key] = ast.literal_eval(value)
            except ValueError:
                kw[key] = str(value)  # fallback to string (avoid need to escape on command line)
        setattr(namespace, self.dest, kw)


def parse_args(args):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-data",
        type=str,
        default=None,
        help="Path to file(s) with training data. When using webdataset, multiple datasources can be combined using the `::` separator.",
    )
    parser.add_argument(
        "--train-data-upsampling-factors",
        type=str,
        default=None,
        help=(
            "When using multiple data sources with webdataset and sampling with replacement, this can be used to upsample specific data sources. "
            "Similar to --train-data, this should be a string with as many numbers as there are data sources, separated by `::` (e.g. 1::2::0.5) "
            "By default, datapoints are sampled uniformly regardless of the dataset sizes."
        )
    )
    parser.add_argument(
        "--val-data",
        type=str,
        default=None,
        help="Path to file(s) with validation data",
    )
    parser.add_argument(
        "--train-num-samples",
        type=int,
        default=None,
        help="Number of samples in dataset. Required for webdataset if not available in info file.",
    )
    parser.add_argument(
        "--val-num-samples",
        type=int,
        default=None,
        help="Number of samples in dataset. Useful for webdataset if not available in info file.",
    )
    parser.add_argument(
        "--dataset-type",
        choices=["webdataset", "csv", "synthetic", "auto", "json", "wids"],
        default="auto",
        help="Which type of dataset to process."
    )
    parser.add_argument(
        "--dataset-resampled",
        default=False,
        action="store_true",
        help="Whether to use sampling with replacement for webdataset shard selection."
    )
    parser.add_argument(
        "--csv-separator",
        type=str,
        default="\t",
        help="For csv-like datasets, which separator to use."
    )
    parser.add_argument(
        "--csv-img-key",
        type=str,
        default="filepath",
        help="For csv-like datasets, the name of the key for the image paths."
    )
    parser.add_argument(
        "--csv-caption-key",
        type=str,
        default="title",
        help="For csv-like datasets, the name of the key for the captions."
    )
    parser.add_argument(
        "--imagenet-val",
        type=str,
        default=None,
        help="Path to imagenet val set for conducting zero shot evaluation.",
    )
    parser.add_argument(
        "--imagenet-v2",
        type=str,
        default=None,
        help="Path to imagenet v2 for conducting zero shot evaluation.",
    )
    parser.add_argument(
        "--logs",
        type=str,
        default="./logs/",
        help="Where to store tensorboard logs. Use None to avoid storing logs.",
    )
    parser.add_argument(
        "--log-local",
        action="store_true",
        default=False,
        help="log files on local master, otherwise global master only.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional identifier for the experiment when storing logs. Otherwise use current time.",
    )
    parser.add_argument(
        "--gpt-tokenizer",
        type=bool,
        default=False,
        help="Use GPT tokenizer for text processing."
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of dataloader workers per GPU."
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Batch size per GPU."
    )
    parser.add_argument(
        "--epochs", type=int, default=32, help="Number of epochs to train for."
    )
    parser.add_argument(
        "--epochs-cooldown", type=int, default=None,
        help="When scheduler w/ cooldown used, perform cooldown from total_epochs - cooldown_epochs onwards."
    )
    parser.add_argument("--lr", type=float, default=None, help="Learning rate.")
    parser.add_argument("--beta1", type=float, default=None, help="Adam beta 1.")
    parser.add_argument("--beta2", type=float, default=None, help="Adam beta 2.")
    parser.add_argument("--eps", type=float, default=None, help="Adam epsilon.")
    parser.add_argument("--wd", type=float, default=0.2, help="Weight decay.")
    parser.add_argument(
        "--optimizer", choices=["adam", "adamw"], default="adamw",
        help="Optimizer implementation; reproduction scripts use Adam.",
    )
    parser.add_argument(
        "--warmup", type=int, default=10000, help="Number of steps to warmup for."
    )
    parser.add_argument(
        "--use-bn-sync",
        default=False,
        action="store_true",
        help="Whether to use batch norm sync.")
    parser.add_argument(
        "--skip-scheduler",
        action="store_true",
        default=False,
        help="Use this flag to skip the learning rate decay.",
    )
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        default='cosine',
        help="LR scheduler. One of: 'cosine', 'const' (constant), 'const-cooldown' (constant w/ cooldown). Default: cosine",
    )
    parser.add_argument(
        "--lr-cooldown-end", type=float, default=0.0,
        help="End learning rate for cooldown schedule. Default: 0"
    )
    parser.add_argument(
        "--lr-cooldown-power", type=float, default=1.0,
        help="Power for polynomial cooldown schedule. Default: 1.0 (linear decay)"
    )
    parser.add_argument(
        "--save-frequency", type=int, default=1, help="How often to save checkpoints."
    )
    parser.add_argument(
        "--save-most-recent",
        action="store_true",
        default=False,
        help="Always save the most recent model trained to epoch_latest.pt.",
    )
    parser.add_argument(
        "--zeroshot-frequency", type=int, default=2, help="How often to run zero shot."
    )
    parser.add_argument(
        "--val-frequency", type=int, default=1, help="How often to run evaluation with val data."
    )
    parser.add_argument(
        "--resume",
        default=None,
        type=str,
        help="path to latest checkpoint (default: none)",
    )
    parser.add_argument(
        "--precision",
        choices=["amp", "amp_bf16", "amp_bfloat16", "bf16", "fp16", "pure_bf16", "pure_fp16", "fp32"],
        default="amp",
        help="Floating point precision."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="RN50",
        help="Name of the vision backbone to use.",
    )
    parser.add_argument(
        "--pretrained",
        default='',
        type=str,
        help="Use a pretrained CLIP model weights with the specified tag or file path.",
    )
    parser.add_argument(
        "--pretrained-image",
        default=False,
        action='store_true',
        help="Load imagenet pretrained weights for image tower backbone if available.",
    )
    parser.add_argument(
        "--lock-image",
        default=False,
        action='store_true',
        help="Lock full image tower by disabling gradients.",
    )
    parser.add_argument(
        "--lock-image-unlocked-groups",
        type=int,
        default=0,
        help="Leave last n image tower layer groups unlocked.",
    )
    parser.add_argument(
        "--lock-image-freeze-bn-stats",
        default=False,
        action='store_true',
        help="Freeze BatchNorm running stats in image tower for any locked layers.",
    )
    parser.add_argument(
        '--image-mean', type=float, nargs='+', default=None, metavar='MEAN',
        help='Override default image mean value of dataset')
    parser.add_argument(
        '--image-std', type=float, nargs='+', default=None, metavar='STD',
        help='Override default image std deviation of of dataset')
    parser.add_argument(
        '--image-interpolation',
        default=None, type=str, choices=['bicubic', 'bilinear', 'random'],
        help="Override default image resize interpolation"
    )
    parser.add_argument(
        '--image-resize-mode',
        default=None, type=str, choices=['shortest', 'longest', 'squash'],
        help="Override default image resize (& crop) mode during inference"
    )
    parser.add_argument('--aug-cfg', nargs='*', default={}, action=ParseKwargs)
    parser.add_argument(
        '--center-crop-train', action='store_true',
        help='Use deterministic resize and center crop for training preprocessing.',
    )
    parser.add_argument(
        "--grad-checkpointing",
        default=False,
        action='store_true',
        help="Enable gradient checkpointing.",
    )
    parser.add_argument(
        "--local-loss",
        default=False,
        action="store_true",
        help="calculate loss w/ local features @ global (instead of realizing full global @ global matrix)"
    )
    parser.add_argument(
        "--gather-with-grad",
        default=False,
        action="store_true",
        help="enable full distributed gradient for feature gather"
    )
    parser.add_argument(
        '--force-image-size', type=int, nargs='+', default=None,
        help='Override default image size'
    )
    parser.add_argument(
        "--force-quick-gelu",
        default=False,
        action='store_true',
        help="Force use of QuickGELU activation for non-OpenAI transformer models.",
    )
    parser.add_argument(
        "--force-patch-dropout",
        default=None,
        type=float,
        help="Override the patch dropout during training, for fine tuning with no dropout near the end as in the paper",
    )
    parser.add_argument(
        "--force-custom-text",
        default=False,
        action='store_true',
        help="Force use of CustomTextCLIP model (separate text-tower).",
    )
    parser.add_argument(
        "--torchscript",
        default=False,
        action='store_true',
        help="torch.jit.script the model, also uses jit version of OpenAI models if pretrained=='openai'",
    )
    parser.add_argument(
        "--torchcompile",
        default=False,
        action='store_true',
        help="torch.compile() the model, requires pytorch 2.0 or later.",
    )
    parser.add_argument(
        "--trace",
        default=False,
        action='store_true',
        help="torch.jit.trace the model for inference / eval only",
    )
    parser.add_argument(
        "--accum-freq", type=int, default=1, help="Update the model every --acum-freq steps."
    )
    # arguments for distributed training
    parser.add_argument(
        "--dist-url",
        default="env://",
        type=str,
        help="url used to set up distributed training",
    )
    parser.add_argument(
        "--dist-backend", default="nccl", type=str, help="distributed backend"
    )
    parser.add_argument(
        "--report-to",
        default='',
        type=str,
        help="Options are ['wandb', 'tensorboard', 'wandb,tensorboard']"
    )
    parser.add_argument(
        "--wandb-notes",
        default='',
        type=str,
        help="Notes if logging with wandb"
    )
    parser.add_argument(
        "--wandb-project-name",
        type=str,
        default='open-clip',
        help="Name of the project if logging with wandb.",
    )
    parser.add_argument(
        "--debug",
        default=False,
        action="store_true",
        help="If true, more information is logged."
    )
    parser.add_argument(
        "--copy-codebase",
        default=False,
        action="store_true",
        help="If true, we copy the entire base on the log directory, and execute from there."
    )
    parser.add_argument(
        "--horovod",
        default=False,
        action="store_true",
        help="Use horovod for distributed training."
    )
    parser.add_argument(
        "--ddp-static-graph",
        default=False,
        action='store_true',
        help="Enable static graph optimization for DDP in PyTorch >= 1.11.",
    )
    parser.add_argument(
        "--no-set-device-rank",
        default=False,
        action="store_true",
        help="Don't set device index from local rank (when CUDA_VISIBLE_DEVICES restricted to one per proc)."
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Default random seed."
    )
    parser.add_argument(
        "--grad-clip-norm", type=float, default=None, help="Gradient clip."
    )
    # --clip-weight
    parser.add_argument(
        "--clip-weight",
        type=float,
        default=1.0,
        help="Weight assigned to clip loss.",
    )
    parser.add_argument(
        "--lock-text",
        default=False,
        action='store_true',
        help="Lock full text tower by disabling gradients.",
    )
    parser.add_argument(
        "--lock-text-unlocked-layers",
        type=int,
        default=0,
        help="Leave last n text tower layer groups unlocked.",
    )
    parser.add_argument(
        "--lock-text-freeze-layer-norm",
        default=False,
        action='store_true',
        help="Freeze LayerNorm running stats in text tower for any locked layers.",
    )
    parser.add_argument(
        "--log-every-n-steps",
        type=int,
        default=100,
        help="Log every n steps to tensorboard/console/wandb.",
    )
    parser.add_argument(
        "--coca-caption-loss-weight",
        type=float,
        default=2.0,
        help="Weight assigned to caption loss in CoCa."
    )
    parser.add_argument(
        "--coca-contrastive-loss-weight",
        type=float,
        default=1.0,
        help="Weight assigned to contrastive loss when training CoCa."
    )
    parser.add_argument(
        "--remote-sync",
        type=str,
        default=None,
        help="Optinoally sync with a remote path specified by this arg",
    )
    parser.add_argument(
        "--remote-sync-frequency",
        type=int,
        default=300,
        help="How frequently to sync to a remote directly if --remote-sync is not None.",
    )
    parser.add_argument(
        "--remote-sync-protocol",
        choices=["s3", "fsspec"],
        default="s3",
        help="How to do the remote sync backup if --remote-sync is not None.",
    )
    parser.add_argument(
        "--delete-previous-checkpoint",
        default=False,
        action="store_true",
        help="If true, delete previous checkpoint after storing a new one."
    )
    parser.add_argument(
        "--distill-model",
        default=None,
        help='Which model arch to distill from, if any.'
    )
    parser.add_argument(
        "--distill-pretrained",
        default=None,
        help='Which pre-trained weights to distill from, if any.'
    )
    parser.add_argument(
        "--use-bnb-linear",
        default=None,
        help='Replace the network linear layers from the bitsandbytes library. '
        'Allows int8 training/inference, etc.'
    )
    parser.add_argument(
        "--siglip",
        default=False,
        action="store_true",
        help='Use SigLip (sigmoid) loss.'
    )
    # add custom arguments here
    # add improved_0
    parser.add_argument(
        "--improved_0",
        default=False,
        action="store_true",
        help="Use improved_0 loss."
    )
    # add tokenizer path (supports local huggingface configs only)
    parser.add_argument(
        "--tokenizer-path",
        default=None,
        type=str,
        help="Path to the custom tokenizer config dir. Context length is fixed at 77, same as openai clip."
    )
    parser.add_argument(
        '--context-length',
        default=77,
        type=int,
        help="Context length for the tokenizer."
    )
    # add bert tokenizer path (supports local huggingface configs only)
    parser.add_argument(
        "--bert-tokenizer-path",
        default=None,
        type=str,
        help="Path to the custom bert tokenizer config dir. This will overwrite --tokenizer-path config."
    )
    parser.add_argument(
        "--with-repetition",
        default=False,
        action="store_true",
        help="Use repetition shuffler for training."
    )
    parser.add_argument(
        "--csv-repeat-pattern-key",
        type=str,
        default='repetition',
        help="For csv-like datasets, the name of the key for the repetition pattern."
    )
    # define the custom text encoder to replace text encoder in the model
    parser.add_argument(
        "--custom-text-encoder",
        default=None,
        type=str,
        help="Path to the custom text encoder model. Can be folders downloaded from HuggingFace. Use this with --force-custom-text."
    )
    parser.add_argument(
        "--use-slide-loss",
        default=False,
        action="store_true",
        help="Use SlideLoss for training."
    )
    # hf_preprocess points to the hf visual model (if any), for building hf image preprocessing pipeline
    parser.add_argument(
        "--hf-preprocess",
        default=None,
        type=str,
        help="HuggingFace model name to use for image preprocessing pipeline."
    )
    # CGD related parameters
    # use CGD training if the route is not none. the path to membership_db
    parser.add_argument(
        "--memberships-db",
        default=None,
        type=str,
        help="Path to the membership database for CGD training."
    )
    parser.add_argument(
        "--kgraph-db",
        default=None,
        type=str,
        help="Path to the membership database for dissim training."
    )
    # n-steps-per-block for training
    parser.add_argument(
        "--n-steps-per-block",
        type=int,
        default=20,
        help="Number of steps per block for training."
    )
    # all-data-at-first-block to give a total epoch 0 training
    parser.add_argument(
        "--all-data-at-first-block",
        default=False,
        action="store_true",
        help="Use all data at the first block."
    )
    # round-train for give a full batch if cannot select enough data for a block
    parser.add_argument(
        "--round-train",
        default=False,
        action="store_true",
        help="Use all data at the first block."
    )
    # high low concept ratio for selecting data
    parser.add_argument(
        "--high-concept-ratio",
        type=float,
        default=0.33,
        help="Ratio of high/low concept data."
    )
    # data-to-kill for ending the training with uniform calculation. Default is none, specify a int value like 20000000
    parser.add_argument(
        "--data-to-kill",
        type=int,
        default=None,
        help="Stop after this many training samples and derive the corresponding epoch count."
    )
    # ema-alpha for exponential moving average of concept masteries
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=None,
        help="Exponential moving average alpha for concept masteries."
    )
    parser.add_argument(
        "--csv-prefix",
        "--csv-suffix",
        dest="csv_suffix",
        type=str,
        default="",
        help="Root prepended to relative image paths in CSV files. --csv-suffix is a deprecated alias."
    )
    parser.add_argument(
        "--class-h5",
        type=str,
        default=None,
        help="Path for the class h5 file."
    )
    parser.add_argument(
        "--lock-all-except-projector",
        default=False,
        help="Lock all backbone layers both text and vision, except the projector."
    )
    parser.add_argument(
        "--train-projectors-epochs",
        type=int,
        default=0,
        help="Number of epochs to train the projectors but lock all other parts."
    )
    parser.add_argument(
        "--eval-ids-and-memberships-h5",
        type=str,
        default=None,
        help="Path to the eval ids and memberships h5 file."
    )
    parser.add_argument(
        "--directed-selection",
        default=False,
        action="store_true",
        help="Use directed selection for id selection in lipbac."
    )
    parser.add_argument(
        "--hard-labels-h5",
        default=None,
        type=str,
        help="Path to the hard class labels, this will enable class sampling training, and to use class neighbour loss by default."
    )
    parser.add_argument(
        "--class-neighbour-loss-alpha",
        default=0.2,
        type=float,
        help="Alpha for the class neighbour loss, controls the inter modal constrative loss."
    )
    parser.add_argument(
        "--class-neighbour-loss-beta",
        default=0.2,
        type=float,
        help="Beta for the class neighbour loss, controls the intra modal constrative loss."
    )
    parser.add_argument(
        "--alpha-beta-decay",
        default=0.,
        type=float,
        help="Decay rate for alpha and beta, will be multiplied by (1-decay) per step. It alaso decays the prob that sample from concepts texts to alt captions."
    )
    parser.add_argument(
        "--decay-mode",
        default="exponential",
        type=str,
        choices=['exponential', 'linear', 'cosine', 'none'],
        help="Decay mode for alpha and beta, one of ['exponential', 'linear', logarithmic', 'none', 'sqrt']."
    )
    parser.add_argument(
        "--disable-intra-modal-loss",
        default=False,
        action="store_true",
        help="Disable intra modal loss."
    )
    parser.add_argument(
        "--use-memory-bank",
        default=False,
        action="store_true",
        help="Use memory bank (size 16384) for class neighbour training."
    )
    parser.add_argument(
        "--train-with-concept-texts",
        default=False,
        action="store_true",
        help="Train with concept texts. Must provide concepts json if enabled."
    )
    parser.add_argument(
        "--desc-prob-h5",
        default=None,
        type=str,
        help="Path to the description probability h5 file. Will also enables extra batch training. Must be provided together with --concepts-json."
    )
    parser.add_argument(
        "--concepts-json",
        default=None,
        type=str,
        help="Path to the concepts json file. Will also enables extra batch training. Must be provided together with ----desc-prob-h5."
    )
    parser.add_argument(
        "--extra-batch-size",
        default=512,
        type=int,
        help="Extra batch size sampled from concepts json per GPU for extra batch training."
    )
    parser.add_argument(
        "--use-prob-batch-decay",
        default=False,
        action="store_true",
        help="Use probability batch decay but not epoch decay for conceptual text altered training."
    )
    parser.add_argument(
        "--pivot",
        default=False,
        action="store_true",
        help="Use Pivot training with --concepts-json and --concept-ids-h5."
    )
    parser.add_argument(
        "--concept-ids-h5", "--concept-pos-neg-ids",
        dest="concept_pos_neg_ids",
        default=None,
        type=str,
        help="Path to the top-K concept ids HDF5 file."
    )
    parser.add_argument(
        "--pivot-k", type=int, default=3,
        help="Retrieved concepts per image; the paper uses K=3.",
    )
    parser.set_defaults(voc=True, ioc=True, toc=False)
    parser.add_argument(
        "--toc",
        action='store_true',
        help="Enable the optional text-ontology consistency ablation."
    )
    parser.add_argument(
        "--disable-ioc",
        dest="ioc",
        action='store_false',
        help="Disable image-ontology consistency."
    )
    parser.add_argument(
        "--disable-voc",
        dest="voc",
        action='store_false',
        help="Disable visual-ontology consistency."
    )
    # weight for the voc toc ioc
    parser.add_argument(
        "--voc-weight",
        type=float,
        default=1.0,
        help="Weight for the VOC loss."
    )
    parser.add_argument(
        "--toc-weight",
        type=float,
        default=1.0,
        help="Weight for the TOC loss."
    )
    parser.add_argument(
        "--ioc-weight",
        type=float,
        default=1.0,
        help="Weight for the IOC loss."
    )
    parser.add_argument(
        "--label-smoothing",
        default=0,
        type=float,
        help="Label smoothing value."
    )

    args = parser.parse_args(args)

    if args.pivot and (not args.concepts_json or not args.concept_pos_neg_ids):
        parser.error("--pivot requires --concepts-json and --concept-ids-h5")
    if args.pivot and args.accum_freq != 1:
        parser.error("Pivot currently requires --accum-freq 1")
    if args.pivot_k < 1:
        parser.error("--pivot-k must be positive")

    # If some params are not passed, we use the default values based on model name.
    default_params = get_default_params(args.model)
    for name, val in default_params.items():
        if getattr(args, name) is None:
            setattr(args, name, val)

    return args
