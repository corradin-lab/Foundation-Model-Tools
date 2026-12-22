"""The pilot optimizes every layer and uses only the start of a long LR schedule."""

import math
import sys
from functools import partial

import numpy as np
from sklearn.metrics import roc_auc_score

CHECKPOINT = "zhihan1996/DNABERT-2-117M"
REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"


def schedule(epochs, batches, horizon=None):
    if horizon is None:
        horizon = max(epochs, 30)
    if not 1 <= epochs <= horizon or batches < 1:
        raise ValueError("Need 1 <= --epochs <= --schedule-epochs and nonempty batches")
    total = horizon * batches
    # A single optimizer step at the first warm-up LR of zero never trains.
    return total, 0 if batches == 1 else min(50, total // 10)


def _pretrained():
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BertConfig,
    )

    options = {"revision": REVISION, "trust_remote_code": True}
    tok = AutoTokenizer.from_pretrained(CHECKPOINT, use_fast=True, **options)
    # DNABERT-2's remote sequence classifier expects the standard BertConfig.
    config = BertConfig.from_pretrained(
        CHECKPOINT,
        revision=REVISION,
        num_labels=2,
        id2label={0: "GROUP_B", 1: "GROUP_A"},
        label2id={"GROUP_B": 0, "GROUP_A": 1},
    )
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, config=config, **options)
    module = sys.modules[type(model).__module__]
    if hasattr(module, "flash_attn_qkvpacked_func"):
        module.flash_attn_qkvpacked_func = None  # use the pilot's PyTorch attention path
    if not any(name.endswith("Wqkv") for name, _ in model.named_modules()):
        raise ValueError("Expected the DNABERT-2 backbone")
    return tok, model


def _collate(rows, pad):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    tokens, y = zip(*rows)
    ids = pad_sequence(
        [torch.tensor(x, dtype=torch.long) for x in tokens], batch_first=True, padding_value=pad
    )
    lengths = torch.tensor([len(x) for x in tokens])
    mask = (torch.arange(ids.shape[1])[None, :] < lengths[:, None]).long()
    return {"input_ids": ids, "attention_mask": mask, "labels": torch.tensor(y, dtype=torch.long)}


class Classifier:
    def __init__(self, settings, seeds, device):
        try:
            import safetensors.torch  # noqa: F401 - check the save dependency before fitting
            import torch
            from transformers import set_seed
        except ImportError as exc:
            raise RuntimeError(
                "Install the model dependencies with pip install '.[model]'"
            ) from exc
        self.torch = torch
        self.settings = settings
        self.seeds = seeds
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable. Check your allocation or use --device cpu.")
        precision = settings["precision"]
        if precision == "auto":
            precision = "fp16" if self.device == "cuda" else "fp32"
        if self.device == "cpu" and precision != "fp32":
            raise ValueError("Use --precision fp32 or auto on CPU")
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU does not support bfloat16")
        self.dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        self.runtime = {
            "device": self.device,
            "precision": precision,
            "cuda": torch.version.cuda,
            "hardware": torch.cuda.get_device_name() if self.device == "cuda" else "CPU",
        }
        set_seed(seeds["model"])
        self.tokenizer, self.net = _pretrained()
        if not self.tokenizer.is_fast or self.tokenizer.pad_token_id is None:
            raise ValueError("Checkpoint must include a fast tokenizer with padding")
        self.net.to(self.device)
        print(f"Loaded {CHECKPOINT} on {self.runtime['hardware']} ({precision})", flush=True)

    def encode(self, sequences):
        rows = []
        limit = min(512, self.net.config.max_position_embeddings)
        for j in range(0, len(sequences), 512):
            group = sequences[j : j + 512]
            data = self.tokenizer(
                group,
                truncation=False,
                return_special_tokens_mask=True,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            for ids, mask in zip(data["input_ids"], data["special_tokens_mask"], strict=True):
                if len(ids) > limit or not any(
                    not s and t != self.tokenizer.unk_token_id
                    for t, s in zip(ids, mask, strict=True)
                ):
                    raise ValueError(
                        f"Sequence {len(rows) + 1} exceeds {limit} tokens or has no usable tokens"
                    )
                rows.append(tuple(ids))
        if len(rows) != len(sequences):
            raise ValueError("Unexpected tokenizer output length")
        return rows

    def batches(self, tokens, labels=None):
        torch = self.torch
        training = labels is not None
        gen = torch.Generator().manual_seed(self.seeds["loader"]) if training else None
        if labels is None:
            labels = [0] * len(tokens)
        return torch.utils.data.DataLoader(
            list(zip(tokens, labels, strict=True)),
            shuffle=training,
            generator=gen,
            batch_size=self.settings["batch_size" if training else "eval_batch_size"],
            pin_memory=self.device == "cuda",
            collate_fn=partial(_collate, pad=self.tokenizer.pad_token_id),
        )

    def amp(self):
        return self.torch.autocast(self.device, dtype=self.dtype, enabled=self.dtype is not None)

    def infer(self, tokens, embeddings=False):
        torch = self.torch
        self.net.eval()
        pieces = []
        with torch.inference_mode():
            for batch in self.batches(tokens):
                batch.pop("labels")
                inputs = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                if embeddings:
                    hidden = self.net.bert(**inputs)[0]
                    weights = inputs["attention_mask"].unsqueeze(-1)
                    values = (hidden.float() * weights).sum(1) / weights.sum(1).clamp_min(1)
                else:
                    with self.amp():
                        logits = self.net(**inputs).logits
                    values = logits.float().softmax(-1)[:, 1]
                pieces.append(values.cpu().numpy())
        result = np.concatenate(pieces)
        if len(result) != len(tokens) or not np.isfinite(result).all():
            raise ValueError("Invalid predictions. Inspect the GPU environment and precision.")
        return result

    def score(self, sequences):
        return self.infer(self.encode(sequences))

    def fit(self, train, y, dev, yd):
        from transformers import get_linear_schedule_with_warmup, set_seed

        torch = self.torch
        args = self.settings
        set_seed(self.seeds["model"])
        self.net.requires_grad_(True)
        train_loader = self.batches(train, y)
        decay, no_decay = [], []
        for name, p in self.net.named_parameters():
            target = no_decay if name.endswith(("bias", "LayerNorm.weight")) else decay
            target.append(p)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
            lr=args["learning_rate"],
        )
        total, warmup = schedule(args["epochs"], len(train_loader), args["schedule_epochs"])
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total)
        scaler = torch.amp.GradScaler("cuda", enabled=self.dtype == torch.float16)
        history = []
        best, chosen, state = -math.inf, 0, None
        for epoch in range(1, args["epochs"] + 1):
            self.net.train()
            loss_sum = torch.zeros((), device=self.device)
            updated = 0
            effective = 0
            for step, batch in enumerate(train_loader, 1):
                inputs = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with self.amp():
                    loss = self.net(**inputs).loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                old = scaler.get_scale()
                nonzero = optimizer.param_groups[0]["lr"] > 0
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old:
                    scheduler.step()
                    updated += 1
                    effective += int(nonzero)
                loss_sum += loss.detach() * len(inputs["labels"])
                if step % 500 == 0:
                    print(f"Epoch {epoch}, batch {step}/{len(train_loader)}", flush=True)
            mean_loss = loss_sum.item() / len(y)
            if not effective or not math.isfinite(mean_loss):
                raise ValueError("Training failed numerically. Try --precision fp32.")
            pred = self.infer(dev)
            auc = float(roc_auc_score(yd, pred))
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": mean_loss,
                    "dev_auroc": auc,
                    "dev_score_sd": float(pred.std()),
                    "updates": updated,
                    "nonzero_lr_updates": effective,
                    "lr_end": optimizer.param_groups[0]["lr"],
                }
            )
            print(
                f"Epoch {epoch}, training loss {mean_loss:.5f}, validation AUROC {auc:.5f}",
                flush=True,
            )
            if auc > best:
                best, chosen = auc, epoch
                state = {
                    k: v.detach().to("cpu", copy=True) for k, v in self.net.state_dict().items()
                }
            elif epoch - chosen >= args["patience"]:
                break
        self.net.load_state_dict(state, strict=True)
        self.net.eval()
        return {
            "history": history,
            "selected_epoch": chosen,
            "validation_auroc": best,
            "warmup_steps": warmup,
            "schedule_steps": total,
        }

    def save(self, path):
        from safetensors.torch import save_file

        save_file(
            {k: v.detach().cpu().contiguous().clone() for k, v in self.net.state_dict().items()},
            str(path),
        )

    def restore(self, path):
        from safetensors.torch import load_file

        self.net.load_state_dict(load_file(str(path)), strict=True)
        self.net.eval()
