"""Diffusers wrapper for the legacy LTXV 2B distilled checkpoint."""

from __future__ import annotations

import logging
import os
from typing import Any, ClassVar, cast

import torch
from PIL import Image

from api_types import ImageConditioningInput
from services.fast_video_pipeline.fast_video_pipeline import VideoPipelineModelType

logger = logging.getLogger(__name__)


class LTXLegacy2BVideoPipeline:
    pipeline_kind: ClassVar[VideoPipelineModelType] = "legacy_2b"

    @staticmethod
    def create(
        checkpoint_path: str,
        gemma_root: str | None,
        upsampler_path: str,
        device: torch.device,
        streaming_prefetch_count: int | None,
        loras: list[tuple[str, float]] | None = None,
        low_memory_single_stage: bool = False,
        pipeline_kind: VideoPipelineModelType = "legacy_2b",
    ) -> "LTXLegacy2BVideoPipeline":
        del gemma_root, upsampler_path, streaming_prefetch_count, loras, low_memory_single_stage, pipeline_kind
        return LTXLegacy2BVideoPipeline(checkpoint_path=checkpoint_path, device=device)

    def __init__(self, checkpoint_path: str, device: torch.device) -> None:
        self._checkpoint_path = checkpoint_path
        self._device = device
        self._t2v_pipeline: Any | None = None
        self._i2v_pipeline: Any | None = None

    def _dtype(self) -> torch.dtype:
        return torch.bfloat16 if self._device.type in {"cuda", "mps"} else torch.float32

    def _load_t2v(self) -> Any:
        if self._t2v_pipeline is None:
            from diffusers.pipelines.ltx.pipeline_ltx import LTXPipeline

            logger.info("Loading legacy LTXV 2B text-to-video pipeline from %s", self._checkpoint_path)
            pipeline_cls = cast(Any, LTXPipeline)
            self._t2v_pipeline = pipeline_cls.from_single_file(
                self._checkpoint_path,
                torch_dtype=self._dtype(),
            )
            pipeline = cast(Any, self._t2v_pipeline)
            pipeline.to(self._device)
        return cast(Any, self._t2v_pipeline)

    def _load_i2v(self) -> Any:
        if self._i2v_pipeline is None:
            from diffusers.pipelines.ltx.pipeline_ltx_image2video import LTXImageToVideoPipeline

            logger.info("Loading legacy LTXV 2B image-to-video pipeline from %s", self._checkpoint_path)
            pipeline_cls = cast(Any, LTXImageToVideoPipeline)
            self._i2v_pipeline = pipeline_cls.from_single_file(
                self._checkpoint_path,
                torch_dtype=self._dtype(),
            )
            pipeline = cast(Any, self._i2v_pipeline)
            pipeline.to(self._device)
        return cast(Any, self._i2v_pipeline)

    def _export_frames(self, frames: Any, output_path: str, fps: int) -> None:
        from diffusers.utils.export_utils import export_to_video
        from diffusers.video_processor import VideoProcessor

        if isinstance(frames, torch.Tensor):
            processor = cast(Any, VideoProcessor())
            processed = cast(list[Any], processor.postprocess_video(frames, output_type="pil"))
            video_frames = cast(list[Image.Image], processed[0] if processed and isinstance(processed[0], list) else processed)
        elif frames and isinstance(frames[0], list):
            video_frames = cast(list[Image.Image], frames[0])
        else:
            video_frames = cast(list[Image.Image], frames)

        export_to_video(video_frames, output_video_path=output_path, fps=fps)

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
        generator_device = self._device.type if self._device.type != "mps" else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        negative_prompt = "worst quality, inconsistent motion, blurry, jittery"

        if images:
            source = Image.open(images[0].path).convert("RGB")
            source = source.resize((width, height))
            result = self._load_i2v()(
                image=source,
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=int(frame_rate),
                num_inference_steps=8,
                guidance_scale=3.0,
                generator=generator,
                output_type="pil",
            )
        else:
            result = self._load_t2v()(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=int(frame_rate),
                num_inference_steps=8,
                guidance_scale=3.0,
                generator=generator,
                output_type="pil",
            )

        self._export_frames(result.frames, output_path=output_path, fps=int(frame_rate))

    def warmup(self, output_path: str) -> None:
        self.generate(
            prompt="test warmup",
            seed=42,
            height=256,
            width=448,
            num_frames=9,
            frame_rate=8,
            images=[],
            output_path=output_path,
        )
        if os.path.exists(output_path):
            os.unlink(output_path)

    def compile_transformer(self) -> None:
        logger.info("Skipping torch.compile() for legacy LTXV 2B diffusers pipeline")
