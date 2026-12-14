"""Embedding-based semantic ranking pipeline using sentence-transformers."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.adapters.base import clean_html
from src.config import VALID_EMBEDDING_DEVICES, EmbeddingsConfig
from src.db import Database
from src.models import Job, UserProfile

logger = logging.getLogger("jobmatcher.pipeline.ranker")


def _is_cuda_capability_supported(
    capability: Tuple[int, int],
    arch_list: Sequence[str],
) -> bool:
    """
    Check whether a CUDA compute capability `(major, minor)` is supported by the
    installed PyTorch build's `get_arch_list()` (e.g. `['sm_75', 'sm_80', 'sm_100']`).
    """
    if not arch_list:
        return False
    major, minor = int(capability[0]), int(capability[1])
    cap_num = major * 10 + minor
    for arch in arch_list:
        norm = str(arch).strip().lower()
        m_sm = re.match(r"^sm_(\d+)", norm)
        if m_sm and int(m_sm.group(1)) == cap_num:
            return True
        m_compute = re.match(r"^compute_(\d+)", norm)
        if m_compute and int(m_compute.group(1)) <= cap_num:
            return True
    return False


def _is_cuda_runtime_error(exc: BaseException) -> bool:
    """Return True if `exc` looks like a CUDA / accelerator execution error."""
    msg = str(exc).lower()
    cls_name = type(exc).__name__.lower()
    return (
        "cuda" in msg
        or "no kernel image" in msg
        or "accelerator" in cls_name
        or "cublas" in msg
        or "cudnn" in msg
    )


def _get_cuda_device_label(torch_mod: Any) -> str:
    """Best-effort human-readable CUDA device name prefix without failing on mocks."""
    try:
        if hasattr(torch_mod.cuda, "get_device_name"):
            name = torch_mod.cuda.get_device_name(0)
            if name:
                return f" '{name}'"
    except Exception:
        pass
    return ""


def resolve_embedding_device(requested: str = "cpu") -> str:
    """
    Resolve the PyTorch device for SentenceTransformer according to `embeddings.device`:
      - 'cpu': never touch CUDA; always returns 'cpu'.
      - 'auto': use 'cuda' only when `torch.cuda.is_available()` and GPU compute
        capability is present in `torch.cuda.get_arch_list()`; otherwise log one
        warning and fall back to 'cpu'.
      - 'cuda': require available + supported CUDA, raising RuntimeError otherwise.
    """
    norm = (requested or "cpu").strip().lower()
    if norm not in VALID_EMBEDDING_DEVICES:
        raise ValueError(
            f"Invalid embeddings.device '{requested}'. Valid values: {', '.join(VALID_EMBEDDING_DEVICES)}."
        )
    if norm == "cpu":
        return "cpu"

    import torch

    if not torch.cuda.is_available():
        if norm == "cuda":
            raise RuntimeError(
                "embeddings.device is set to 'cuda', but CUDA is not available in the installed PyTorch build. "
                "Set `embeddings.device: cpu` in config.yaml or install CPU-only torch."
            )
        return "cpu"

    cap = torch.cuda.get_device_capability(0)
    arch_list = list(torch.cuda.get_arch_list() or [])
    if _is_cuda_capability_supported(cap, arch_list):
        return "cuda"

    cap_str = f"sm_{int(cap[0])}{int(cap[1])}"
    supported_str = ", ".join(str(a) for a in arch_list) if arch_list else "none"
    gpu_label = _get_cuda_device_label(torch)
    if norm == "cuda":
        raise RuntimeError(
            f"embeddings.device is set to 'cuda', but GPU{gpu_label} ({cap_str}) is not supported by the "
            f"installed PyTorch build (supported: {supported_str}). "
            "Set `embeddings.device: cpu` in config.yaml or install CPU-only torch."
        )

    logger.warning(
        "CUDA GPU%s (%s) is not supported by the installed PyTorch build (supported: %s); "
        "falling back to CPU for embeddings.",
        gpu_label,
        cap_str,
        supported_str,
    )
    return "cpu"


def build_profile_texts(profile: UserProfile | Dict[str, Any]) -> List[str]:
    """
    Build multiple textual representations from user profile for embedding comparison.

    Generates role-specific, skill-specific, and combined profile texts.
    """
    if isinstance(profile, dict):
        target_roles = profile.get("target_roles", [])
        skills = profile.get("skills", [])
        summary = profile.get("summary", "")
    else:
        target_roles = profile.target_roles
        skills = profile.skills
        summary = profile.summary

    texts: List[str] = []

    # 1. Individual target role representations
    for role in target_roles:
        clean_role = role.strip()
        if clean_role:
            texts.append(f"Target Role: {clean_role}")

    # 2. Key skills representation
    if skills:
        skills_str = ", ".join(s.strip() for s in skills if s.strip())
        if skills_str:
            texts.append(f"Technical Skills and Proficiencies: {skills_str}")

    # 3. Summary representation
    if summary and summary.strip():
        texts.append(f"Professional Summary: {summary.strip()}")

    # 4. Comprehensive combined representation
    parts: List[str] = []
    if target_roles:
        parts.append(f"Roles: {', '.join(target_roles)}")
    if skills:
        parts.append(f"Skills: {', '.join(skills)}")
    if summary:
        parts.append(f"Summary: {summary.strip()}")

    combined = "\n".join(parts).strip()
    if combined:
        texts.append(combined)

    # Fallback if profile is empty
    if not texts:
        texts.append("Software Engineer Developer")

    return texts


def prepare_job_text_for_embedding(job: Job) -> str:
    """
    Format job text for embedding: title + company + department (if present) + first ~1,000 characters of description.

    Strips any remaining HTML tags.
    """
    clean_desc = clean_html(job.description)
    truncated_desc = clean_desc[:1000].strip()
    parts = [job.title, f"at {job.company}"]
    if job.department:
        parts.append(f"- {job.department}")
    header = " ".join(parts)
    return f"{header}\n\n{truncated_desc}".strip()


class EmbeddingRanker:
    """Ranks jobs against user profile using sentence-transformers and cosine similarity."""

    def __init__(
        self,
        config: EmbeddingsConfig,
        db: Optional[Database] = None,
        model_instance: Any = None,
    ):
        self.config = config
        self.db = db
        self.model_name = config.model
        self.requested_device = getattr(config, "device", "cpu")
        self._model = model_instance
        self._owns_model = model_instance is None
        self._resolved_device: Optional[str] = None
        self._encoded_once = False

    def _load_model_on_device(self, device: str) -> Any:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name, device=device)

    @property
    def model(self) -> Any:
        """Lazy load sentence-transformers model with safe device resolution."""
        if self._model is None:
            device = resolve_embedding_device(self.requested_device)
            logger.info("Loading sentence-transformers model: %s", self.model_name)
            try:
                loaded = self._load_model_on_device(device)
            except RuntimeError as exc:
                if _is_cuda_runtime_error(exc) and device == "cuda":
                    if self.requested_device == "auto":
                        logger.warning(
                            "CUDA embedding model load failed (%s); falling back to CPU.",
                            exc,
                        )
                        device = "cpu"
                        loaded = self._load_model_on_device("cpu")
                    else:
                        raise RuntimeError(
                            f"Failed to load embedding model '{self.model_name}' on CUDA ({exc}). "
                            "Set `embeddings.device: cpu` in config.yaml or install CPU-only torch."
                        ) from exc
                else:
                    raise
            self._resolved_device = device
            logger.info("Embeddings device: %s", device)
            self._model = loaded
        return self._model

    def _encode(self, texts: List[str], **kwargs: Any) -> np.ndarray:
        model = self.model
        try:
            result = model.encode(texts, **kwargs)
            self._encoded_once = True
            return result
        except RuntimeError as exc:
            if (
                self._owns_model
                and self._resolved_device == "cuda"
                and _is_cuda_runtime_error(exc)
            ):
                if not self._encoded_once and self.requested_device == "auto":
                    logger.warning(
                        "CUDA embedding inference failed (%s); falling back to CPU.",
                        exc,
                    )
                    self._resolved_device = "cpu"
                    self._model = self._load_model_on_device("cpu")
                    logger.info("Embeddings device: cpu")
                    result = self._model.encode(texts, **kwargs)
                    self._encoded_once = True
                    return result
                if self.requested_device == "cuda":
                    raise RuntimeError(
                        f"CUDA embedding inference failed ({exc}). "
                        "Set `embeddings.device: cpu` in config.yaml or install CPU-only torch."
                    ) from exc
            raise

    def compute_similarities(
        self,
        jobs: List[Job],
        profile: UserProfile | Dict[str, Any],
    ) -> Dict[str, float]:
        """
        Compute max cosine similarity against user profile texts for every job in `jobs`
        without filtering by min_score or clamping to top_n.
        """
        if not jobs:
            return {}

        # 1. Fetch cached embeddings from SQLite where available
        cached_embeddings: Dict[str, np.ndarray] = {}
        if self.db:
            job_ids = [j.id for j in jobs]
            cached_embeddings = self.db.get_embeddings_batch(job_ids, self.model_name)
            logger.debug(
                "Found %d cached embeddings in database out of %d jobs",
                len(cached_embeddings),
                len(jobs),
            )

        # 2. Identify jobs needing embedding computation
        jobs_to_embed: List[Job] = [
            j for j in jobs if j.id not in cached_embeddings
        ]

        if jobs_to_embed:
            texts_to_embed = [
                prepare_job_text_for_embedding(j) for j in jobs_to_embed
            ]
            logger.info(
                "Computing embeddings for %d new jobs in batches of %d",
                len(jobs_to_embed),
                self.config.batch_size,
            )
            new_embeddings = self._encode(
                texts_to_embed,
                batch_size=self.config.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            new_cache_items = []
            for job, emb in zip(jobs_to_embed, new_embeddings):
                cached_embeddings[job.id] = emb
                new_cache_items.append((job.id, self.model_name, emb))

            if self.db and new_cache_items:
                self.db.save_embeddings_batch(new_cache_items)

        # 3. Build and encode profile texts
        profile_texts = build_profile_texts(profile)
        profile_embs = self._encode(
            profile_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        # 4. Compute cosine similarity for each job (dot product on normalized vectors)
        similarities_by_id: Dict[str, float] = {}
        for job in jobs:
            job_emb = cached_embeddings.get(job.id)
            if job_emb is None:
                continue
            similarities = np.dot(profile_embs, job_emb)
            max_sim = float(np.max(similarities))
            similarities_by_id[job.id] = round(max_sim, 4)

        return similarities_by_id

    def rank(
        self,
        jobs: List[Job],
        profile: UserProfile | Dict[str, Any],
    ) -> List[Job]:
        """
        Rank jobs using max cosine similarity against user profile texts.

        Returns top N jobs (default 30, between 20-50 from config) above min_score.
        Does NOT call any LLM.
        """
        if not jobs:
            return []

        logger.info(
            "Ranking %d filtered jobs using embedding model '%s'",
            len(jobs),
            self.model_name,
        )

        similarities_by_id = self.compute_similarities(jobs, profile)

        scored_jobs: List[Job] = []
        for job in jobs:
            max_sim = similarities_by_id.get(job.id)
            if max_sim is None:
                continue
            if max_sim >= self.config.min_score:
                scored_job = job.model_copy(
                    update={"embedding_score": max_sim}
                )
                scored_jobs.append(scored_job)

        # Sort descending by embedding similarity score
        scored_jobs.sort(key=lambda j: j.embedding_score or 0.0, reverse=True)

        # Keep top N (default 30, bounded 20-50)
        top_n = max(20, min(50, self.config.top_n))
        top_jobs = scored_jobs[:top_n]

        logger.info(
            "Embedding ranking complete: %d jobs passed min_score threshold (>= %.2f); returning top %d",
            len(scored_jobs),
            self.config.min_score,
            len(top_jobs),
        )
        return top_jobs
