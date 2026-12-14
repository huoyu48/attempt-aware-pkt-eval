"""Thin intervention adapters around the vendored pyKT source models.

The model architectures live unchanged under ``vendor/pykt-toolkit`` at the
commit recorded in ``vendor/pykt-toolkit.commit``.  These adapters have two
jobs only:

1. expose the existing target-conditioned experiment interface; and
2. support two explicitly selected neutral-response encodings: the existing
   0.5 interpolation and a learnable MASK representation initialized at that
   same midpoint.

For ordinary binary inputs each adapter calls the original pyKT forward path.
Tests require its output to be numerically identical to that source path.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
PYKT_ROOT = ROOT / "vendor" / "pykt-toolkit"
if str(PYKT_ROOT) not in sys.path:
    sys.path.insert(0, str(PYKT_ROOT))

# Import only the four source modules.  The upstream ``pykt.models`` package
# initializer eagerly imports every model plus optional experiment dependencies
# (wandb and entmax), none of which are required by this study.
if "pykt" not in sys.modules:
    pykt_package = types.ModuleType("pykt")
    pykt_package.__path__ = [str(PYKT_ROOT / "pykt")]
    sys.modules["pykt"] = pykt_package
if "pykt.models" not in sys.modules:
    models_package = types.ModuleType("pykt.models")
    models_package.__path__ = [str(PYKT_ROOT / "pykt" / "models")]
    sys.modules["pykt.models"] = models_package

from pykt.models.akt import AKT as PyKTAKT  # noqa: E402
from pykt.models.dkt import DKT as PyKTDKT  # noqa: E402
from pykt.models.sakt import SAKT as PyKTSAKT  # noqa: E402
from pykt.models.simplekt import simpleKT as PyKTSimpleKT  # noqa: E402


SOURCE_COMMIT = "f766468f1d3083f737e5fde22a17a08de0d52552"
NEUTRAL_RESPONSE_MODES = ("interpolate", "learned_mask")


def _validate_neutral_response_mode(mode: str) -> str:
    if mode not in NEUTRAL_RESPONSE_MODES:
        raise ValueError(
            f"Unknown neutral response mode: {mode}; expected one of "
            f"{NEUTRAL_RESPONSE_MODES}"
        )
    return mode


def _validate_intervention_responses(responses: torch.Tensor) -> None:
    valid = (responses == 0.0) | (responses == 0.5) | (responses == 1.0)
    if not bool(torch.all(valid).item()):
        values = torch.unique(responses.detach()).cpu().tolist()
        raise ValueError(f"Intervention responses must be 0, 0.5, or 1; got {values}")


def _has_fractional_response(responses: torch.Tensor) -> bool:
    if not responses.is_floating_point():
        return False
    return bool(torch.any((responses != 0.0) & (responses != 1.0)).item())


def _binary_embedding(
    embedding: nn.Embedding,
    responses: torch.Tensor,
    neutral_embedding: torch.Tensor | None = None,
) -> torch.Tensor:
    """Encode binary responses and optionally replace 0.5 with a learned MASK."""

    _validate_intervention_responses(responses)
    values = responses.to(dtype=embedding.weight.dtype).clamp(0.0, 1.0).unsqueeze(-1)
    incorrect = embedding.weight[0].view(*([1] * responses.ndim), -1)
    correct = embedding.weight[1].view(*([1] * responses.ndim), -1)
    encoded = incorrect * (1.0 - values) + correct * values
    if neutral_embedding is None:
        return encoded
    neutral = neutral_embedding.view(*([1] * responses.ndim), -1)
    return torch.where((responses == 0.5).unsqueeze(-1), neutral, encoded)


def _interaction_embedding(
    embedding: nn.Embedding,
    problem_ids: torch.Tensor,
    responses: torch.Tensor,
    num_concepts: int,
    neutral_embedding: nn.Embedding | None = None,
) -> torch.Tensor:
    _validate_intervention_responses(responses)
    incorrect = embedding(problem_ids.long())
    correct = embedding(problem_ids.long() + num_concepts)
    values = responses.to(dtype=incorrect.dtype).clamp(0.0, 1.0).unsqueeze(-1)
    encoded = incorrect * (1.0 - values) + correct * values
    if neutral_embedding is None:
        return encoded
    neutral = neutral_embedding(problem_ids.long())
    return torch.where((responses == 0.5).unsqueeze(-1), neutral, encoded)


class InterventionDKT(PyKTDKT):
    def __init__(self, *args, neutral_response_mode: str = "interpolate", **kwargs):
        super().__init__(*args, **kwargs)
        self.neutral_response_mode = _validate_neutral_response_mode(
            neutral_response_mode
        )
        self.neutral_interaction_emb: nn.Embedding | None = None
        if self.neutral_response_mode == "learned_mask":
            self.neutral_interaction_emb = nn.Embedding(self.num_c, self.emb_size)
            with torch.no_grad():
                midpoint = (
                    self.interaction_emb.weight[: self.num_c]
                    + self.interaction_emb.weight[self.num_c: 2 * self.num_c]
                ) / 2
                self.neutral_interaction_emb.weight.copy_(midpoint)

    def forward(self, q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        if not _has_fractional_response(r):
            return super().forward(q.long(), r.long())
        xemb = _interaction_embedding(
            self.interaction_emb, q, r, self.num_c,
            neutral_embedding=self.neutral_interaction_emb,
        )
        hidden, _ = self.lstm_layer(xemb)
        return torch.sigmoid(self.out_layer(self.dropout_layer(hidden)))


class InterventionSAKT(PyKTSAKT):
    def __init__(self, *args, neutral_response_mode: str = "interpolate", **kwargs):
        super().__init__(*args, **kwargs)
        self.neutral_response_mode = _validate_neutral_response_mode(
            neutral_response_mode
        )
        self.neutral_interaction_emb: nn.Embedding | None = None
        if self.neutral_response_mode == "learned_mask":
            self.neutral_interaction_emb = nn.Embedding(self.num_c, self.emb_size)
            with torch.no_grad():
                midpoint = (
                    self.interaction_emb.weight[: self.num_c]
                    + self.interaction_emb.weight[self.num_c: 2 * self.num_c]
                ) / 2
                self.neutral_interaction_emb.weight.copy_(midpoint)

    def base_emb(
        self, q: torch.Tensor, r: torch.Tensor, qry: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not _has_fractional_response(r):
            return super().base_emb(q.long(), r.long(), qry.long())
        query_embedding = self.exercise_emb(qry.long())
        interaction_embedding = _interaction_embedding(
            self.interaction_emb, q, r, self.num_c,
            neutral_embedding=self.neutral_interaction_emb,
        )
        position_embedding = self.position_emb(
            torch.arange(interaction_embedding.shape[1], device=q.device)
        )
        return query_embedding, interaction_embedding + position_embedding


class InterventionAKT(PyKTAKT):
    def __init__(self, *args, neutral_response_mode: str = "interpolate", **kwargs):
        super().__init__(*args, **kwargs)
        self.neutral_response_mode = _validate_neutral_response_mode(
            neutral_response_mode
        )
        self.neutral_qa_embedding: nn.Parameter | None = None
        self.neutral_qa_diff_embedding: nn.Parameter | None = None
        if self.neutral_response_mode == "learned_mask":
            self.neutral_qa_embedding = nn.Parameter(
                ((self.qa_embed.weight[0] + self.qa_embed.weight[1]) / 2).detach().clone()
            )
            self.neutral_qa_diff_embedding = nn.Parameter(
                (
                    (self.qa_embed_diff.weight[0] + self.qa_embed_diff.weight[1])
                    / 2
                ).detach().clone()
            )

    def forward(
        self,
        q_data: torch.Tensor,
        target: torch.Tensor,
        pid_data: torch.Tensor | None = None,
        qtest: bool = False,
    ):
        if not _has_fractional_response(target):
            return super().forward(q_data.long(), target.long(), pid_data.long(), qtest)

        q_data = q_data.long()
        pid_data = pid_data.long()
        q_embed_data = self.q_embed(q_data)
        if self.separate_qa:
            raise NotImplementedError(
                "Fractional intervention responses are implemented for the "
                "source configuration separate_qa=False only"
            )
        qa_embed_data = _binary_embedding(
            self.qa_embed, target, self.neutral_qa_embedding
        ) + q_embed_data

        pid_embed_data = self.difficult_param(pid_data)
        q_embed_diff_data = self.q_embed_diff(q_data)
        q_embed_data = q_embed_data + pid_embed_data * q_embed_diff_data
        qa_embed_diff_data = _binary_embedding(
            self.qa_embed_diff, target, self.neutral_qa_diff_embedding
        )
        qa_embed_data = qa_embed_data + pid_embed_data * (
            qa_embed_diff_data + q_embed_diff_data
        )
        c_reg_loss = (pid_embed_data**2.0).sum() * self.l2

        d_output = self.model(q_embed_data, qa_embed_data, pid_embed_data)
        concat_q = torch.cat([d_output, q_embed_data], dim=-1)
        predictions = torch.sigmoid(self.out(concat_q).squeeze(-1))
        if qtest:
            return predictions, c_reg_loss, concat_q
        return predictions, c_reg_loss


class InterventionSimpleKT(PyKTSimpleKT):
    def __init__(self, *args, neutral_response_mode: str = "interpolate", **kwargs):
        super().__init__(*args, **kwargs)
        self.neutral_response_mode = _validate_neutral_response_mode(
            neutral_response_mode
        )
        self.neutral_qa_embedding: nn.Parameter | None = None
        self.neutral_qa_diff_embedding: nn.Parameter | None = None
        if self.neutral_response_mode == "learned_mask":
            self.neutral_qa_embedding = nn.Parameter(
                ((self.qa_embed.weight[0] + self.qa_embed.weight[1]) / 2).detach().clone()
            )
            self.neutral_qa_diff_embedding = nn.Parameter(
                (
                    (self.qa_embed_diff.weight[0] + self.qa_embed_diff.weight[1])
                    / 2
                ).detach().clone()
            )

    def forward_full_sequences(
        self,
        q_data: torch.Tensor,
        target: torch.Tensor,
        pid_data: torch.Tensor,
    ) -> torch.Tensor:
        """Run the source SimpleKT on complete aligned q/r sequences."""

        if not _has_fractional_response(target):
            dcur = {
                "qseqs": pid_data[:, :-1].long(),
                "cseqs": q_data[:, :-1].long(),
                "rseqs": target[:, :-1].long(),
                "shft_qseqs": pid_data[:, 1:].long(),
                "shft_cseqs": q_data[:, 1:].long(),
                "shft_rseqs": target[:, 1:].long(),
            }
            return super().forward(dcur)

        q_data = q_data.long()
        pid_data = pid_data.long()
        q_embed_data = self.q_embed(q_data)
        if self.separate_qa:
            raise NotImplementedError(
                "Fractional intervention responses are implemented for the "
                "source configuration separate_qa=False only"
            )
        qa_embed_data = _binary_embedding(
            self.qa_embed, target, self.neutral_qa_embedding
        ) + q_embed_data

        if self.n_pid > 0 and self.emb_type.find("norasch") == -1:
            q_embed_diff_data = self.q_embed_diff(q_data)
            pid_embed_data = self.difficult_param(pid_data)
            q_embed_data = q_embed_data + pid_embed_data * q_embed_diff_data
            if self.emb_type.find("aktrasch") != -1:
                qa_embed_diff_data = _binary_embedding(
                    self.qa_embed_diff, target, self.neutral_qa_diff_embedding
                )
                qa_embed_data = qa_embed_data + pid_embed_data * (
                    qa_embed_diff_data + q_embed_diff_data
                )

        d_output = self.model(q_embed_data, qa_embed_data)
        concat_q = torch.cat([d_output, q_embed_data], dim=-1)
        return torch.sigmoid(self.out(concat_q).squeeze(-1))


SOURCE_MODEL_CONFIGS = {
    "DKT": {"learning_rate": 1e-3, "emb_size": 200, "dropout": 0.1},
    "SAKT": {
        "learning_rate": 1e-3,
        "emb_size": 256,
        "num_attn_heads": 8,
        "dropout": 0.2,
        "num_en": 1,
    },
    "AKT": {
        "learning_rate": 1e-5,
        "d_model": 256,
        "n_blocks": 1,
        "dropout": 0.05,
        "d_ff": 256,
        "num_attn_heads": 8,
    },
    "SimpleKT": {
        "learning_rate": 1e-4,
        "d_model": 256,
        "n_blocks": 2,
        "dropout": 0.1,
        "d_ff": 256,
        "num_attn_heads": 4,
        "final_fc_dim": 256,
        "final_fc_dim2": 256,
    },
}


class SourceAttemptModel(nn.Module):
    """Use an original pyKT architecture for one target-conditioned prediction."""

    def __init__(
        self, name: str, num_problems: int, max_seq_len: int,
        neutral_response_mode: str = "interpolate",
    ) -> None:
        super().__init__()
        self.name = name
        self.num_problems = num_problems
        self.neutral_response_mode = _validate_neutral_response_mode(
            neutral_response_mode
        )
        config = SOURCE_MODEL_CONFIGS[name]
        if name == "DKT":
            self.source_model = InterventionDKT(
                num_problems, config["emb_size"], config["dropout"],
                neutral_response_mode=self.neutral_response_mode,
            )
        elif name == "SAKT":
            self.source_model = InterventionSAKT(
                num_problems,
                max_seq_len,
                config["emb_size"],
                config["num_attn_heads"],
                config["dropout"],
                config["num_en"],
                neutral_response_mode=self.neutral_response_mode,
            )
        elif name == "AKT":
            self.source_model = InterventionAKT(
                num_problems,
                num_problems,
                config["d_model"],
                config["n_blocks"],
                config["dropout"],
                d_ff=config["d_ff"],
                num_attn_heads=config["num_attn_heads"],
                neutral_response_mode=self.neutral_response_mode,
            )
        elif name == "SimpleKT":
            self.source_model = InterventionSimpleKT(
                num_problems,
                num_problems,
                config["d_model"],
                config["n_blocks"],
                config["dropout"],
                d_ff=config["d_ff"],
                num_attn_heads=config["num_attn_heads"],
                final_fc_dim=config["final_fc_dim"],
                final_fc_dim2=config["final_fc_dim2"],
                seq_len=max_seq_len + 1,
                neutral_response_mode=self.neutral_response_mode,
            )
        else:
            raise ValueError(f"Unknown pyKT source model: {name}")

    @property
    def learning_rate(self) -> float:
        return float(SOURCE_MODEL_CONFIGS[self.name]["learning_rate"])

    def forward(
        self,
        history_problem_ids: torch.Tensor,
        history_responses: torch.Tensor,
        target_problem_ids: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = history_mask.sum(dim=1).long()
        batch_indices = torch.arange(len(lengths), device=lengths.device)
        target_ids = target_problem_ids[batch_indices, lengths - 1].long()

        if self.name == "DKT":
            all_predictions = self.source_model(history_problem_ids, history_responses)
            predictions = all_predictions[batch_indices, lengths - 1, target_ids]
            return predictions, predictions.new_zeros(())

        if self.name == "SAKT":
            query = target_ids[:, None].expand_as(history_problem_ids)
            all_predictions = self.source_model(
                history_problem_ids, history_responses, query
            )
            predictions = all_predictions[batch_indices, lengths - 1]
            return predictions, predictions.new_zeros(())

        full_length = history_problem_ids.shape[1] + 1
        full_problem = torch.zeros(
            len(lengths), full_length, dtype=torch.long, device=history_problem_ids.device
        )
        full_response = torch.zeros(
            len(lengths), full_length, dtype=history_responses.dtype,
            device=history_responses.device,
        )
        full_problem[:, :-1] = history_problem_ids
        full_response[:, :-1] = history_responses
        full_problem[batch_indices, lengths] = target_ids

        if self.name == "AKT":
            all_predictions, regularization = self.source_model(
                full_problem, full_response, full_problem
            )
        else:
            all_predictions = self.source_model.forward_full_sequences(
                full_problem, full_response, full_problem
            )
            regularization = all_predictions.new_zeros(())
        return all_predictions[batch_indices, lengths], regularization


MODEL_REGISTRY = {name: SourceAttemptModel for name in SOURCE_MODEL_CONFIGS}


def build_source_attempt_model(
    name: str, num_problems: int, max_seq_len: int,
    neutral_response_mode: str = "interpolate",
) -> SourceAttemptModel:
    return SourceAttemptModel(
        name, num_problems, max_seq_len,
        neutral_response_mode=neutral_response_mode,
    )
