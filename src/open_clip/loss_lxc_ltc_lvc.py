"""Pivot losses: ITC plus image/ontology and visual/ontology consistency."""

import torch
from torch import nn
from torch.nn import functional as F

try:
    import torch.distributed.nn
    from torch import distributed as dist
except ImportError:  # pragma: no cover
    dist = None

try:
    import horovod.torch as hvd
except ImportError:  # pragma: no cover
    hvd = None


def gather_features_single(
    features,
    local_loss=False,
    gather_with_grad=False,
    rank=0,
    world_size=1,
    use_horovod=False,
):
    """Gather equal-sized tensors while retaining local floating gradients."""
    if world_size <= 1:
        return features
    if use_horovod:
        if hvd is None:
            raise RuntimeError("Horovod is not installed")
        if gather_with_grad:
            return hvd.allgather(features)
        with torch.no_grad():
            return hvd.allgather(features)
    if dist is None:
        raise RuntimeError("torch.distributed is unavailable")
    if gather_with_grad and (features.is_floating_point() or features.is_complex()):
        return torch.cat(torch.distributed.nn.all_gather(features), dim=0)
    gathered = [torch.zeros_like(features) for _ in range(world_size)]
    dist.all_gather(gathered, features)
    if not local_loss and (features.is_floating_point() or features.is_complex()):
        gathered[rank] = features
    return torch.cat(gathered, dim=0)


def _soft_cross_entropy(logits, targets):
    log_probabilities = F.log_softmax(logits, dim=-1)
    # Mask first: 0 * -inf is NaN when VOC masks self logits.
    selected = torch.where(
        targets > 0, log_probabilities, torch.zeros_like(log_probabilities)
    )
    return -(targets * selected).sum(dim=-1)


class PivotLoss(nn.Module):
    """Compute the Pivot training objective.

    ``concept_ids`` is ``B x K`` and ``concept_text_ids`` is ``B*K``. Each
    ontology-text id identifies the concept that produced that narration.
    """

    def __init__(
        self,
        local_loss=False,
        gather_with_grad=False,
        cache_labels=False,
        rank=0,
        world_size=1,
        use_horovod=False,
        ioc=True,
        toc=False,
        voc=True,
        ioc_weight=1.0,
        toc_weight=1.0,
        voc_weight=1.0,
        **_legacy_kwargs,
    ):
        super().__init__()
        if local_loss:
            raise ValueError("PivotLoss requires global batches; do not use --local-loss")
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod
        self.ioc = ioc
        self.toc = toc
        self.voc = voc
        self.ioc_weight = ioc_weight
        self.toc_weight = toc_weight
        self.voc_weight = voc_weight

    def _gather_features(self, value):
        return gather_features_single(
            value, self.local_loss, self.gather_with_grad, self.rank,
            self.world_size, self.use_horovod,
        )

    def _gather_ids(self, value):
        return gather_features_single(
            value, True, False, self.rank, self.world_size, self.use_horovod,
        )

    @staticmethod
    def ontology_targets(image_concept_ids, sampled_concept_ids):
        target = (
            image_concept_ids.unsqueeze(-1)
            == sampled_concept_ids.reshape(1, 1, -1)
        ).any(dim=1).float()
        if (target.sum(dim=1) == 0).any() or (target.sum(dim=0) == 0).any():
            raise ValueError("Every image and ontology occurrence must have a positive pair")
        return (
            target / target.sum(dim=1, keepdim=True),
            target.T / target.T.sum(dim=1, keepdim=True),
        )

    @staticmethod
    def visual_targets(image_concept_ids):
        shared = (
            image_concept_ids[:, None, :, None]
            == image_concept_ids[None, :, None, :]
        ).any(dim=(2, 3))
        shared.fill_diagonal_(False)
        active = shared.any(dim=1)
        targets = shared.float()
        targets[active] /= targets[active].sum(dim=1, keepdim=True)
        return targets, active

    def forward(
        self,
        image_features,
        text_features,
        logit_scale,
        output_dict=False,
        pos_text_features=None,
        concept_text_ids=None,
        concept_ids=None,
        no_aux_loss=False,
        **_legacy_kwargs,
    ):
        images = self._gather_features(image_features)
        texts = self._gather_features(text_features)
        labels = torch.arange(images.shape[0], device=images.device)
        image_text_logits = logit_scale * images @ texts.T
        clip_loss = (
            F.cross_entropy(image_text_logits, labels)
            + F.cross_entropy(image_text_logits.T, labels)
        ) / 2
        losses = {"clip_loss": clip_loss}
        if pos_text_features is None or no_aux_loss:
            return losses if output_dict else clip_loss
        if concept_text_ids is None or concept_ids is None:
            raise ValueError("Pivot losses require concept_text_ids and concept_ids")

        ontology = self._gather_features(pos_text_features)
        sampled_ids = self._gather_ids(concept_text_ids)
        image_ids = self._gather_ids(concept_ids)
        i2o_target, o2i_target = self.ontology_targets(image_ids, sampled_ids)
        i2o_target = i2o_target.to(dtype=images.dtype)
        o2i_target = o2i_target.to(dtype=images.dtype)

        if self.ioc:
            logits = logit_scale * images @ ontology.T
            ioc_loss = (
                _soft_cross_entropy(logits, i2o_target).mean()
                + _soft_cross_entropy(logits.T, o2i_target).mean()
            ) / 2
            losses["ioc_loss"] = self.ioc_weight * ioc_loss

        # TOC is an optional ablation and is disabled by default.
        if self.toc:
            logits = logit_scale * texts @ ontology.T
            toc_loss = (
                _soft_cross_entropy(logits, i2o_target).mean()
                + _soft_cross_entropy(logits.T, o2i_target).mean()
            ) / 2
            losses["toc_loss"] = self.toc_weight * toc_loss

        if self.voc:
            target, active = self.visual_targets(image_ids)
            target = target.to(dtype=images.dtype)
            if active.any():
                logits = logit_scale * images @ images.T
                diagonal = torch.eye(
                    images.shape[0], dtype=torch.bool, device=images.device
                )
                logits = logits.masked_fill(diagonal, float("-inf"))
                voc_loss = _soft_cross_entropy(logits[active], target[active]).mean()
            else:
                voc_loss = images.sum() * 0.0
            losses["voc_loss"] = self.voc_weight * voc_loss

        return losses if output_dict else sum(losses.values())
