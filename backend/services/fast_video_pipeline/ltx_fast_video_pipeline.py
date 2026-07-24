"""LTX fast video pipeline wrapper."""

from __future__ import annotations

from collections.abc import Iterator
import logging
import os
from typing import Any, ClassVar, cast

import torch

from api_types import ImageConditioningInput
from services.fast_video_pipeline.fast_video_pipeline import FastVideoPipeline, VideoPipelineModelType
from services.ltx_pipeline_common import (
    default_tiling_config,
    encode_video_output,
    offload_mode_for_prefetch_count,
    video_chunks_number,
)
from services.services_utils import AudioOrNone, TilingConfigType, device_supports_fp8


class LTXFastVideoPipeline:
    pipeline_kind: ClassVar[VideoPipelineModelType] = "fast"

    @staticmethod
    def create(
        checkpoint_path: str,
        gemma_root: str | None,
        upsampler_path: str,
        device: torch.device,
        streaming_prefetch_count: int | None,
        loras: list[tuple[str, float]] | None = None,
        low_memory_single_stage: bool = False,
        pipeline_kind: VideoPipelineModelType = "fast",
    ) -> FastVideoPipeline:
        if pipeline_kind == "legacy_2b":
            from services.fast_video_pipeline.ltx_legacy_2b_video_pipeline import LTXLegacy2BVideoPipeline

            return LTXLegacy2BVideoPipeline.create(
                checkpoint_path=checkpoint_path,
                gemma_root=gemma_root,
                upsampler_path=upsampler_path,
                device=device,
                streaming_prefetch_count=streaming_prefetch_count,
                loras=loras,
                low_memory_single_stage=low_memory_single_stage,
                pipeline_kind=pipeline_kind,
            )

        return LTXFastVideoPipeline(
            checkpoint_path=checkpoint_path,
            gemma_root=gemma_root,
            upsampler_path=upsampler_path,
            device=device,
            streaming_prefetch_count=streaming_prefetch_count,
            loras=loras or [],
            low_memory_single_stage=low_memory_single_stage,
        )

    def __init__(
        self,
        checkpoint_path: str,
        gemma_root: str | None,
        upsampler_path: str,
        device: torch.device,
        streaming_prefetch_count: int | None,
        loras: list[tuple[str, float]] | None = None,
        low_memory_single_stage: bool = False,
    ) -> None:
        from ltx_core.loader.primitives import LoraPathStrengthAndSDOps
        from ltx_core.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP
        from ltx_core.quantization.fp8_cast import build_policy as build_fp8_cast_policy
        from ltx_pipelines.distilled import DistilledPipeline

        self._checkpoint_path = checkpoint_path
        self._gemma_root = gemma_root
        self._upsampler_path = upsampler_path
        self._device = device
        self._offload_mode = offload_mode_for_prefetch_count(streaming_prefetch_count, device)
        self._quantization = build_fp8_cast_policy(checkpoint_path) if device_supports_fp8(device) else None
        self._loras = loras or []
        self._low_memory_single_stage = low_memory_single_stage
        self.pipeline: Any

        lora_entries = [
            LoraPathStrengthAndSDOps(path=path, strength=scale, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP)
            for path, scale in self._loras
        ]

        if low_memory_single_stage:
            from services.ltx_pipeline_common import DistilledNativePipeline

            self.pipeline = DistilledNativePipeline(
                checkpoint_path=checkpoint_path,
                gemma_root=gemma_root,
                device=device,
                quantization=self._quantization,
                loras=lora_entries,
                offload_mode=self._offload_mode,
            )
        else:
            self.pipeline = DistilledPipeline(
                distilled_checkpoint_path=checkpoint_path,
                gemma_root=cast(str, gemma_root),
                spatial_upsampler_path=upsampler_path,
                loras=lora_entries,
                device=device,
                quantization=self._quantization,
                offload_mode=self._offload_mode,
            )

    def _run_inference(
        self,
        prompt: str,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        images: list[ImageConditioningInput],
        tiling_config: TilingConfigType,
    ) -> tuple[torch.Tensor | Iterator[torch.Tensor], AudioOrNone]:
        from ltx_pipelines.utils.args import ImageConditioningInput as _LtxImageInput

        return self.pipeline(
            prompt=prompt,
            seed=seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=frame_rate,
            images=[_LtxImageInput(img.path, img.frame_idx, img.strength) for img in images],
            tiling_config=tiling_config,
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        images: list[ImageConditioningInput],
        output_path: str,
    ) -> None:
        tiling_config = default_tiling_config()
        video, audio = self._run_inference(
            prompt=prompt,
            seed=seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=frame_rate,
            images=images,
            tiling_config=tiling_config,
        )
        chunks = video_chunks_number(num_frames, tiling_config)
        encode_video_output(video=video, audio=audio, fps=int(frame_rate), output_path=output_path, video_chunks_number_value=chunks)

    @torch.inference_mode()
    def warmup(self, output_path: str) -> None:
        warmup_frames = 9
        tiling_config = default_tiling_config()

        try:
            video, audio = self._run_inference(
                prompt="test warmup",
                seed=42,
                height=256,
                width=384,
                num_frames=warmup_frames,
                frame_rate=8,
                images=[],
                tiling_config=tiling_config,
            )
            chunks = video_chunks_number(warmup_frames, tiling_config)
            encode_video_output(video=video, audio=audio, fps=8, output_path=output_path, video_chunks_number_value=chunks)
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def compile_transformer(self) -> None:
        from ltx_core.loader.primitives import LoraPathStrengthAndSDOps
        from ltx_core.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP
        from ltx_core.model.transformer.compiling import CompilationConfig
        from ltx_pipelines.distilled import DistilledPipeline

        if self._low_memory_single_stage:
            logging.info("Skipping torch.compile() in macOS low-memory single-stage mode")
            return

        lora_entries = [
            LoraPathStrengthAndSDOps(path=path, strength=scale, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP)
            for path, scale in self._loras
        ]

        self.pipeline = DistilledPipeline(
            distilled_checkpoint_path=self._checkpoint_path,
            gemma_root=cast(str, self._gemma_root),
            spatial_upsampler_path=self._upsampler_path,
            loras=lora_entries,
            device=self._device,
            quantization=self._quantization,
            offload_mode=self._offload_mode,
            compilation_config=CompilationConfig(),
        )
