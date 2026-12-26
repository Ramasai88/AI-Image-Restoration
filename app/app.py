"""Gradio web application and restoration service orchestration."""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from evaluation.metrics import (
    EvaluationResult,
    ReferenceValidationError,
    evaluate_restoration,
    format_metrics_summary,
)
from models import (
    CheckpointMissingError,
    DEFAULT_CHECKPOINTS_DIR,
    InferenceMemoryError,
    ModelError,
    RealESRGANRestorer,
    RestorationResult,
    RestormerRestorer,
    detect_device,
)
from preprocessing.image_processing import (
    ImageValidationError,
    SUPPORTED_FORMATS_LABEL,
    create_side_by_side_comparison,
    format_dimensions,
    load_image_rgb,
    save_restored_image,
)

try:
    import gradio as gr
except ImportError:  # pragma: no cover - allows non-UI unit tests before pip install
    gr = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MODEL_CHOICES = ("Restormer", "Real-ESRGAN")

CUSTOM_CSS = """
.app-shell {
    max-width: 1320px;
    margin: 0 auto;
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}
.hero-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    padding: 24px 28px;
    border-radius: 12px;
    border: 1px solid #334155;
    margin-bottom: 16px;
}
.hero-header h1 {
    margin: 0 0 6px 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
}
.hero-header p {
    margin: 0;
    color: #cbd5e1;
    font-size: 1rem;
}
.status-strip {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 10px 16px;
    margin-bottom: 16px;
    font-size: 0.9rem;
}
.section-card {
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 14px;
    background: #ffffff;
}
.restore-btn button {
    font-weight: 600 !important;
    min-height: 46px !important;
}
"""


@dataclass
class RestorationRunResponse:
    """Structured result returned by RestorationService.run_restoration."""

    original_rgb: Optional[np.ndarray]
    restored_rgb: Optional[np.ndarray]
    comparison_rgb: Optional[np.ndarray]
    output_file: Optional[str]
    status_message: str
    details_markdown: str
    evaluation_markdown: str
    success: bool


class RestorationService:
    """Coordinates lazy model caching, image validation, restoration, and evaluation."""

    def __init__(
        self,
        checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
        outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    ) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.outputs_dir = Path(outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self._restorers: Dict[Tuple[str, str], Any] = {}

    def get_restorer(self, model_name: str, device: str = "auto") -> Any:
        """Return a cached restorer instance for (model_name, device), creating lazily."""
        normalized_device = (device or "auto").strip().lower()
        key = (model_name, normalized_device)
        if key in self._restorers:
            return self._restorers[key]

        if model_name == "Restormer":
            restorer = RestormerRestorer(
                checkpoint_path=self.checkpoints_dir / "real_denoising.pth",
                device=normalized_device,
            )
        elif model_name == "Real-ESRGAN":
            restorer = RealESRGANRestorer(
                checkpoint_path=self.checkpoints_dir / "RealESRGAN_x4plus.pth",
                device=normalized_device,
            )
        else:
            raise ValueError(
                f"Unknown model selection '{model_name}'. Choose from {', '.join(MODEL_CHOICES)}."
            )

        self._restorers[key] = restorer
        return restorer

    def get_environment_status_markdown(self) -> str:
        """Summarize device availability and local checkpoint status without loading weights."""
        _, device_desc = detect_device("auto")
        restormer_ckpt = self.checkpoints_dir / "real_denoising.pth"
        esrgan_ckpt = self.checkpoints_dir / "RealESRGAN_x4plus.pth"

        def _badge(path: Path) -> str:
            if path.exists() and path.is_file() and path.stat().st_size > 0:
                size_mb = path.stat().st_size / (1024 * 1024)
                return f"Ready (`{path.name}`, {size_mb:.1f} MB)"
            return f"Missing (`checkpoints/{path.name}`)"

        return (
            f"**Compute Device:** {device_desc} &nbsp;|&nbsp; "
            f"**Restormer:** {_badge(restormer_ckpt)} &nbsp;|&nbsp; "
            f"**Real-ESRGAN:** {_badge(esrgan_ckpt)}"
        )

    def run_restoration(
        self,
        image_input: Any,
        model_name: str,
        outscale: float = 4.0,
        tile_size: int = 256,
        device_choice: str = "auto",
        reference_input: Any = None,
    ) -> RestorationRunResponse:
        """Validate inputs, run restoration, save output safely, and optionally evaluate."""
        original_name = (
            Path(image_input).name if isinstance(image_input, (str, Path)) else "uploaded_photo"
        )

        try:
            original_rgb = load_image_rgb(image_input)
        except ImageValidationError as exc:
            return RestorationRunResponse(
                original_rgb=None,
                restored_rgb=None,
                comparison_rgb=None,
                output_file=None,
                status_message=f"**Input Error:** {exc}",
                details_markdown="No restoration run executed.",
                evaluation_markdown=format_metrics_summary(None),
                success=False,
            )

        try:
            restorer = self.get_restorer(model_name=model_name, device=device_choice)
            kwargs: Dict[str, Any] = {}
            if model_name == "Real-ESRGAN":
                kwargs["outscale"] = float(outscale)
                kwargs["tile_size"] = int(tile_size)

            result: RestorationResult = restorer.restore(original_rgb, **kwargs)
        except CheckpointMissingError as exc:
            return RestorationRunResponse(
                original_rgb=original_rgb,
                restored_rgb=None,
                comparison_rgb=None,
                output_file=None,
                status_message=f"**Checkpoint Missing:** {exc}",
                details_markdown=(
                    f"- **Selected Model:** {model_name}\n"
                    f"- **Input Dimensions:** {format_dimensions(original_rgb)}\n"
                    f"- **Status:** Waiting for local checkpoint file."
                ),
                evaluation_markdown=format_metrics_summary(None),
                success=False,
            )
        except InferenceMemoryError as exc:
            return RestorationRunResponse(
                original_rgb=original_rgb,
                restored_rgb=None,
                comparison_rgb=None,
                output_file=None,
                status_message=f"**Memory Error:** {exc}",
                details_markdown=(
                    f"- **Selected Model:** {model_name}\n"
                    f"- **Input Dimensions:** {format_dimensions(original_rgb)}\n"
                    "- **Suggestion:** Reduce tile size (e.g., 128 or 256) or use CPU/smaller input."
                ),
                evaluation_markdown=format_metrics_summary(None),
                success=False,
            )
        except (ModelError, ValueError) as exc:
            return RestorationRunResponse(
                original_rgb=original_rgb,
                restored_rgb=None,
                comparison_rgb=None,
                output_file=None,
                status_message=f"**Restoration Error:** {exc}",
                details_markdown=f"- **Selected Model:** {model_name}",
                evaluation_markdown=format_metrics_summary(None),
                success=False,
            )

        output_path = save_restored_image(
            image_rgb=result.restored_rgb,
            output_dir=self.outputs_dir,
            original_name=original_name,
            model_key=model_name,
            ext=".png",
        )
        comparison_rgb = create_side_by_side_comparison(original_rgb, result.restored_rgb)

        eval_markdown = format_metrics_summary(None)
        if reference_input is not None:
            try:
                reference_rgb = load_image_rgb(reference_input)
                eval_result: EvaluationResult = evaluate_restoration(
                    result.restored_rgb, reference_rgb
                )
                eval_markdown = format_metrics_summary(eval_result)
            except (ImageValidationError, ReferenceValidationError) as exc:
                eval_markdown = f"Evaluation skipped: {exc}"

        load_note = (
            "Cached in memory (0.000 s)"
            if result.model_was_cached
            else f"{result.model_load_time_s:.3f} s (first load)"
        )
        details_md = (
            f"- **Selected Model:** {result.model_name} (`{result.checkpoint_name}`)\n"
            f"- **Execution Device:** {result.device_used}\n"
            f"- **Input Dimensions:** {result.input_size[0]} × {result.input_size[1]} px\n"
            f"- **Restored Dimensions:** {result.output_size[0]} × {result.output_size[1]} px\n"
            f"- **Inference Time:** {result.inference_time_s * 1000.0:.2f} ms "
            f"({result.inference_time_s:.3f} s)\n"
            f"- **Model Load Time:** {load_note}\n"
            f"- **Saved Output:** `{output_path.name}`"
        )

        return RestorationRunResponse(
            original_rgb=original_rgb,
            restored_rgb=result.restored_rgb,
            comparison_rgb=comparison_rgb,
            output_file=str(output_path),
            status_message=(
                f"**Completed:** Restored using **{result.model_name}** in "
                f"**{result.inference_time_s:.3f} s**."
            ),
            details_markdown=details_md,
            evaluation_markdown=eval_markdown,
            success=True,
        )


def _about_project_markdown() -> str:
    return """
### Project Overview
The **AI-Powered Old Photo Restoration System** is a research-oriented desktop/web application built with **PyTorch, OpenCV, and Gradio**. It applies pretrained deep-learning restoration networks to improve noisy, compressed, degraded, and low-resolution photographs.

### Scope & Capability Boundaries
- **Supported input formats:** JPG, JPEG, PNG, and WEBP.
- **Restormer (`real_denoising.pth`):** Targets real-image noise suppression while preserving original pixel dimensions.
- **Real-ESRGAN (`RealESRGAN_x4plus.pth`):** Targets general visual enhancement and super-resolution with configurable output scaling and tiled inference.
- **Important limitation:** Neither selected checkpoint performs dedicated scratch inpainting/removal or automatic black-and-white colorization.

### Privacy & File Safety
Uploaded originals are never overwritten. Restored outputs are written to `outputs/` using sanitized, timestamped filenames.
"""


def _model_info_markdown() -> str:
    return """
### 1. Restormer — Real-Image Denoising
- **Architecture:** `Restormer` (Multi-Dconv Head Transposed Attention + Gated-Dconv Feed-Forward Network in a 4-level encoder-decoder).
- **Checkpoint:** `checkpoints/real_denoising.pth` (`dim=48`, `num_blocks=[4,6,6,8]`, `heads=[1,2,4,8]`, `BiasFree` LayerNorm, `bias=False`).
- **Behavior:** Automatically pads inputs to multiples of 8 during inference and crops back to preserve exact original dimensions.
- **Best suited for:** Grainy, noisy, or sensor-degraded scans where keeping the native resolution is desired.

### 2. Real-ESRGAN — General Enhancement & Super-Resolution
- **Architecture:** `RRDBNet` (23 Residual-in-Residual Dense Blocks, `num_feat=64`, `num_grow_ch=32`, native `4x` upsampling).
- **Checkpoint:** `checkpoints/RealESRGAN_x4plus.pth`.
- **Behavior:** Supports configurable output scaling (`1.0x` to `4.0x`) and overlap-padded tiled inference to keep GPU/CPU memory bounded.
- **Best suited for:** Low-resolution, soft, or compression-degraded photographs requiring sharper details and upscaling.

### Local Checkpoint Requirement
Checkpoints are **never downloaded automatically**. Place `real_denoising.pth` and `RealESRGAN_x4plus.pth` manually in `checkpoints/` before running inference.
"""


def _technical_details_markdown() -> str:
    return """
### Execution Pipeline
1. **Validation & Preprocessing:** Verifies file integrity and supported format (`JPG, JPEG, PNG, WEBP`), normalizes EXIF orientation and color channels to RGB `uint8`, and converts to `[0, 1]` `float32` tensors.
2. **Lazy Model Caching:** Models remain unloaded at startup so the UI launches immediately. Weights are loaded once on first request and reused across subsequent images.
3. **Separated Timing:** Model load time and forward-pass inference time are measured independently.
4. **Reference-Gated Evaluation:** PSNR and SSIM are computed **only** when a clean, dimension-matched reference image is explicitly provided.

### Preliminary Research Benchmarks (Single Reference Image, Synthetic Degradations)
> **Note:** These figures are preliminary results from controlled synthetic degradation experiments on a single reference image and a Tesla T4 (`290 × 290` input). They should not be interpreted as universal performance guarantees across arbitrary historical photographs.

| Degradation Type | Restormer PSNR / SSIM | Real-ESRGAN PSNR / SSIM |
| --- | --- | --- |
| Gaussian Noise | 15.3069 / 0.3750 | 17.0821 / 0.6274 |
| Speckle Noise | 15.5355 / 0.3785 | 17.3976 / 0.6279 |
| Scratches & Dust | 15.5451 / 0.4344 | 17.7881 / 0.7407 |
| Blur & Low Resolution | 15.1834 / 0.2544 | 14.5412 / 0.2786 |

| Runtime Metric (Tesla T4, 290 × 290 input) | Restormer | Real-ESRGAN |
| --- | --- | --- |
| Average Inference Time | 282.47 ms | 551.69 ms |
| Peak GPU Memory | 898.07 MB | 746.13 MB |
"""


def create_demo(service: Optional[RestorationService] = None) -> Any:
    """Build and return the Gradio Blocks interface."""
    if gr is None:
        raise ImportError(
            "Gradio is not installed. Install dependencies with `pip install -r requirements.txt`."
        )

    app_service = service or RestorationService()

    import cv2

    theme = gr.themes.Soft(
        primary_hue="slate",
        secondary_hue="blue",
        neutral_hue="slate",
    )

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: Dict[str, Any] = {"title": "AI-Powered Old Photo Restoration System"}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = theme
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        with gr.Column(elem_classes=["app-shell"]):
            gr.HTML(
                """
                <div class="hero-header">
                    <h1>AI-Powered Old Photo Restoration System</h1>
                    <p>Restore Memories with Deep Learning &mdash; Pretrained Restormer &amp; Real-ESRGAN Research Interface</p>
                </div>
                """
            )

            env_status = gr.Markdown(
                value=app_service.get_environment_status_markdown(),
                elem_classes=["status-strip"],
            )

            with gr.Row(equal_height=False):
                with gr.Column(scale=5, min_width=340):
                    with gr.Group(elem_classes=["section-card"]):
                        gr.Markdown("### 1. Upload & Model Configuration")
                        input_image = gr.Image(
                            label=f"Upload Photograph ({SUPPORTED_FORMATS_LABEL})",
                            type="filepath",
                            sources=["upload"],
                            height=280,
                        )
                        input_dims_box = gr.Textbox(
                            label="Uploaded Image Dimensions",
                            value="Upload an image to inspect dimensions",
                            interactive=False,
                        )

                        model_selector = gr.Radio(
                            choices=list(MODEL_CHOICES),
                            value="Restormer",
                            label="Restoration Model",
                            info="Restormer preserves dimensions; Real-ESRGAN performs super-resolution.",
                        )

                        with gr.Group(visible=False) as realesrgan_options:
                            outscale_slider = gr.Slider(
                                minimum=1.0,
                                maximum=4.0,
                                step=0.5,
                                value=4.0,
                                label="Real-ESRGAN Output Scale",
                                info="Native model upscaling is 4.0x; lower scales resize with Lanczos4.",
                            )
                            tile_dropdown = gr.Dropdown(
                                choices=[0, 128, 256, 400, 512],
                                value=256,
                                label="Tiled Inference Size (px)",
                                info="Use 128–400 to cap memory usage; 0 disables tiling.",
                            )

                        device_dropdown = gr.Dropdown(
                            choices=["auto", "cuda", "cpu"],
                            value="auto",
                            label="Compute Device",
                            info="Uses CUDA automatically when available, with CPU fallback.",
                        )

                        with gr.Accordion(
                            "Optional Evaluation Reference (PSNR / SSIM)", open=False
                        ):
                            gr.Markdown(
                                "Provide a **clean ground-truth reference image** with the exact same "
                                "dimensions as the restored output. Leave empty when restoring real old photos."
                            )
                            reference_image = gr.Image(
                                label="Clean Reference Image (Optional)",
                                type="filepath",
                                sources=["upload"],
                                height=180,
                            )

                        restore_btn = gr.Button(
                            "Restore Photograph",
                            variant="primary",
                            elem_classes=["restore-btn"],
                        )

                        status_banner = gr.Markdown(
                            value="Ready. Upload a photograph and click **Restore Photograph**."
                        )

                with gr.Column(scale=7, min_width=420):
                    with gr.Group(elem_classes=["section-card"]):
                        gr.Markdown("### 2. Restoration Output & Comparison")

                        with gr.Tabs():
                            with gr.Tab("Side-by-Side Comparison"):
                                with gr.Row():
                                    preview_original = gr.Image(
                                        label="Original Photograph",
                                        type="numpy",
                                        interactive=False,
                                        height=320,
                                    )
                                    preview_restored = gr.Image(
                                        label="Restored Photograph",
                                        type="numpy",
                                        interactive=False,
                                        height=320,
                                    )
                                comparison_sheet = gr.Image(
                                    label="Labeled Side-by-Side Comparison",
                                    type="numpy",
                                    interactive=False,
                                    height=300,
                                )

                            if hasattr(gr, "ImageSlider"):
                                with gr.Tab("Interactive Slider"):
                                    slider_compare = gr.ImageSlider(
                                        label="Drag Slider: Original vs. Restored",
                                        type="numpy",
                                        height=420,
                                    )
                            else:
                                slider_compare = None

                        with gr.Row():
                            if hasattr(gr, "DownloadButton"):
                                download_output = gr.DownloadButton(
                                    label="Download Restored Image",
                                    visible=False,
                                )
                            else:
                                download_output = gr.File(
                                    label="Download Restored Image",
                                    interactive=False,
                                    visible=False,
                                )

                        with gr.Row():
                            with gr.Column():
                                gr.Markdown("#### Run Summary")
                                run_details_md = gr.Markdown(
                                    value="Run a restoration to view dimensions, device, and timing."
                                )
                            with gr.Column():
                                gr.Markdown("#### Quantitative Evaluation")
                                eval_metrics_md = gr.Markdown(
                                    value=format_metrics_summary(None)
                                )

            with gr.Tabs():
                with gr.Tab("About Project"):
                    gr.Markdown(_about_project_markdown())
                with gr.Tab("Model Information"):
                    gr.Markdown(_model_info_markdown())
                with gr.Tab("Technical Details & Benchmarks"):
                    gr.Markdown(_technical_details_markdown())

        def _on_model_change(selected_model: str) -> Any:
            return gr.update(visible=(selected_model == "Real-ESRGAN"))

        def _on_image_upload(file_path: Optional[str]) -> Tuple[Optional[np.ndarray], str]:
            if not file_path:
                return None, "Upload an image to inspect dimensions"
            try:
                rgb = load_image_rgb(file_path)
                return rgb, format_dimensions(rgb)
            except ImageValidationError as exc:
                return None, f"Invalid image: {exc}"

        def _on_restore_click(
            image_path: Optional[str],
            model_name: str,
            outscale: float,
            tile_size: int,
            device_choice: str,
            ref_path: Optional[str],
            progress: Any = gr.Progress(track_tqdm=False),
        ) -> Tuple[Any, ...]:
            progress(0.1, desc="Validating input image...")
            response = app_service.run_restoration(
                image_input=image_path,
                model_name=model_name,
                outscale=outscale,
                tile_size=tile_size,
                device_choice=device_choice,
                reference_input=ref_path,
            )
            progress(1.0, desc="Done" if response.success else "Finished with message")

            dl_update = (
                gr.update(value=response.output_file, visible=True)
                if response.success and response.output_file
                else gr.update(value=None, visible=False)
            )
            slider_val = None
            if (
                slider_compare is not None
                and response.original_rgb is not None
                and response.restored_rgb is not None
            ):
                orig_panel = response.original_rgb
                rest_h, rest_w = response.restored_rgb.shape[:2]
                if orig_panel.shape[:2] != (rest_h, rest_w):
                    orig_panel = cv2.resize(
                        orig_panel, (rest_w, rest_h), interpolation=cv2.INTER_CUBIC
                    )
                slider_val = (orig_panel, response.restored_rgb)

            outputs = [
                response.original_rgb,
                response.restored_rgb,
                response.comparison_rgb,
                dl_update,
                response.status_message,
                response.details_markdown,
                response.evaluation_markdown,
                app_service.get_environment_status_markdown(),
            ]
            if slider_compare is not None:
                outputs.append(slider_val)
            return tuple(outputs)

        model_selector.change(
            fn=_on_model_change,
            inputs=[model_selector],
            outputs=[realesrgan_options],
        )

        input_image.change(
            fn=_on_image_upload,
            inputs=[input_image],
            outputs=[preview_original, input_dims_box],
        )

        restore_outputs = [
            preview_original,
            preview_restored,
            comparison_sheet,
            download_output,
            status_banner,
            run_details_md,
            eval_metrics_md,
            env_status,
        ]
        if slider_compare is not None:
            restore_outputs.append(slider_compare)

        restore_btn.click(
            fn=_on_restore_click,
            inputs=[
                input_image,
                model_selector,
                outscale_slider,
                tile_dropdown,
                device_dropdown,
                reference_image,
            ],
            outputs=restore_outputs,
        )

    demo._custom_theme = theme  # stored cleanly for launch()
    return demo


def main(
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
) -> None:
    """Launch the Gradio web application."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    demo = create_demo()
    theme = getattr(demo, "_custom_theme", None)
    launch_params = inspect.signature(demo.launch).parameters
    launch_kwargs: Dict[str, Any] = {
        "server_name": server_name,
        "server_port": server_port,
        "share": share,
    }
    if "css" in launch_params:
        launch_kwargs["css"] = CUSTOM_CSS
    if theme is not None and "theme" in launch_params:
        launch_kwargs["theme"] = theme
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
