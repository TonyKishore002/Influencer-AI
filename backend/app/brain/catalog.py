from __future__ import annotations

from .models import FoundationModelSpec, HardwareProfile

DEV_HARDWARE_PROFILE = HardwareProfile(
    cpu_model="AMD Ryzen 5 7530U",
    physical_cores=6,
    logical_processors=12,
    ram_gb=16.0,
    ram_type="DDR4",
    gpu_summary="Integrated AMD Radeon Graphics (no dedicated NVIDIA GPU)",
    supports_cuda=False,
    cpu_inference_sweet_spot="1.7B–4B Q4_K_M models (~2.0–4.5 GB RAM with 4K context)",
    training_hardware_note=(
        "Local 16 GB DDR4 + CPU-only laptop can run quantized inference comfortably (10–30 tok/s on 3B–4B Q4_K_M), "
        "but QLoRA fine-tuning of 3B–4B models should run on an external CUDA GPU (>=8–12 GB VRAM) or cloud GPU."
    ),
)


def foundation_model_catalog() -> list[FoundationModelSpec]:
    """Curated open-weight foundation model evaluation for STAINCY Brain V0.1 on Ryzen 5 7530U / 16 GB RAM."""
    return [
        FoundationModelSpec(
            model_id="qwen3-4b",
            ollama_tag="qwen3:4b",
            huggingface_repo="Qwen/Qwen3-4B",
            display_name="Qwen3 4B (Primary Recommendation)",
            family="Qwen3",
            parameter_count="4B",
            license="Apache 2.0",
            recommended_quantization="Q4_K_M",
            approx_weights_ram_gb=2.6,
            approx_total_ram_gb_4k_ctx=3.8,
            native_context_window=32768,
            recommended_num_ctx=4096,
            supports_tools=True,
            supports_streaming=True,
            expected_cpu_tok_per_sec="10–20 tok/s",
            fine_tune_support="Full LoRA/QLoRA support via Hugging Face Transformers + PEFT + TRL (external 8–12 GB GPU)",
            recommendation_tier="primary",
            suitability_summary=(
                "Best overall open-weight primary brain for 16 GB RAM CPU laptops: permissive Apache 2.0 license, "
                "strong reasoning and instruction following, native Ollama tool calling, and compact 4B footprint."
            ),
        ),
        FoundationModelSpec(
            model_id="qwen2.5-3b",
            ollama_tag="qwen2.5:3b",
            huggingface_repo="Qwen/Qwen2.5-3B-Instruct",
            display_name="Qwen 2.5 3B Instruct (Recommended Fallback)",
            family="Qwen2.5",
            parameter_count="3B",
            license="Apache 2.0",
            recommended_quantization="Q4_K_M",
            approx_weights_ram_gb=2.1,
            approx_total_ram_gb_4k_ctx=3.0,
            native_context_window=32768,
            recommended_num_ctx=4096,
            supports_tools=True,
            supports_streaming=True,
            expected_cpu_tok_per_sec="15–25 tok/s",
            fine_tune_support="Mature PEFT/TRL LoRA & QLoRA ecosystem (~8 GB VRAM QLoRA)",
            recommendation_tier="fallback",
            suitability_summary=(
                "Fast Apache 2.0 fallback when lower latency matters: strong JSON/tool reliability and ~2.1 GB RAM weights."
            ),
        ),
        FoundationModelSpec(
            model_id="llama3.2-3b",
            ollama_tag="llama3.2:3b",
            huggingface_repo="meta-llama/Llama-3.2-3B-Instruct",
            display_name="Llama 3.2 3B (Installed Local Baseline)",
            family="Llama 3.2",
            parameter_count="3.2B",
            license="Llama 3.2 Community License (custom terms, 700M MAU cap)",
            recommended_quantization="Q4_K_M",
            approx_weights_ram_gb=2.0,
            approx_total_ram_gb_4k_ctx=2.9,
            native_context_window=131072,
            recommended_num_ctx=4096,
            supports_tools=True,
            supports_streaming=True,
            expected_cpu_tok_per_sec="15–25 tok/s",
            fine_tune_support="Widely supported in PEFT/TRL (gated Hugging Face repo requiring Meta license acceptance)",
            recommendation_tier="installed_baseline",
            suitability_summary=(
                "Already installed in Ollama on this machine (`llama3.2:3b`, Q4_K_M, tools capable); great zero-download baseline "
                "prior to pulling Apache 2.0 Qwen3-4B."
            ),
        ),
        FoundationModelSpec(
            model_id="qwen3-1.7b",
            ollama_tag="qwen3:1.7b",
            huggingface_repo="Qwen/Qwen3-1.7B",
            display_name="Qwen3 1.7B (Ultra-Light Fallback)",
            family="Qwen3",
            parameter_count="1.7B",
            license="Apache 2.0",
            recommended_quantization="Q4_K_M",
            approx_weights_ram_gb=1.4,
            approx_total_ram_gb_4k_ctx=2.0,
            native_context_window=32768,
            recommended_num_ctx=4096,
            supports_tools=True,
            supports_streaming=True,
            expected_cpu_tok_per_sec="22–35 tok/s",
            fine_tune_support="Easy QLoRA/LoRA fine-tuning even on 6–8 GB entry GPUs",
            recommendation_tier="ultra_light",
            suitability_summary=(
                "Smallest Apache 2.0 Qwen3 checkpoint with native tool support; useful under heavy multitasking or tight RAM."
            ),
        ),
        FoundationModelSpec(
            model_id="smollm2-135m",
            ollama_tag="smollm2:135m",
            huggingface_repo="HuggingFaceTB/SmolLM2-135M-Instruct",
            display_name="SmolLM2 135M Instruct (CPU LoRA Testbed)",
            family="SmolLM2",
            parameter_count="135M",
            license="Apache 2.0",
            recommended_quantization="FP32 (CPU LoRA) / Q8_0",
            approx_weights_ram_gb=0.26,
            approx_total_ram_gb_4k_ctx=0.65,
            native_context_window=8192,
            recommended_num_ctx=1024,
            supports_tools=False,
            supports_streaming=True,
            expected_cpu_tok_per_sec="40–80 tok/s",
            fine_tune_support=(
                "Genuinely safe for real CPU-only pure-PyTorch LoRA experiments (~257 MB weights, ~0.9–1.2 GB peak RSS) "
                "with strict RAM/thread caps on 16 GB Ryzen 5 7530U."
            ),
            recommendation_tier="training_testbed",
            suitability_summary=(
                "Purpose-chosen Apache 2.0 ultra-compact base model for genuine local CPU LoRA training & eval experiments "
                "without freezing a 16 GB laptop. Production chat continues using 3B–4B Ollama models."
            ),
        ),
        FoundationModelSpec(
            model_id="gemma3-4b",
            ollama_tag="gemma3:4b",
            huggingface_repo="google/gemma-3-4b-it",
            display_name="Gemma 3 4B (Chat-Only Reference)",
            family="Gemma 3",
            parameter_count="4B",
            license="Gemma Terms of Use",
            recommended_quantization="Q4_K_M",
            approx_weights_ram_gb=2.9,
            approx_total_ram_gb_4k_ctx=4.0,
            native_context_window=131072,
            recommended_num_ctx=4096,
            supports_tools=False,
            supports_streaming=True,
            expected_cpu_tok_per_sec="12–20 tok/s",
            fine_tune_support="Supported in PEFT/TRL; note standard Ollama gemma3 tags lack native `tools` capability",
            recommendation_tier="reference",
            suitability_summary=(
                "Strong natural dialogue and multimodal vision, but standard Ollama `gemma3:4b` tags lack native tool-calling "
                "support so Qwen3-4B is preferred as STAINCY's primary agentic brain."
            ),
        ),
        FoundationModelSpec(
            model_id="llama3-8b",
            ollama_tag="llama3:8b",
            huggingface_repo="meta-llama/Meta-Llama-3-8B-Instruct",
            display_name="Llama 3 8B (Heavyweight Upper Bound)",
            family="Llama 3",
            parameter_count="8.0B",
            license="Llama 3 Community License",
            recommended_quantization="Q4_0",
            approx_weights_ram_gb=4.7,
            approx_total_ram_gb_4k_ctx=6.5,
            native_context_window=8192,
            recommended_num_ctx=4096,
            supports_tools=False,
            supports_streaming=True,
            expected_cpu_tok_per_sec="5–10 tok/s",
            fine_tune_support="Requires ~10–16 GB VRAM GPU for QLoRA fine-tuning; too slow for snappy CPU chat/agents",
            recommendation_tier="reference",
            suitability_summary=(
                "Already present in local Ollama cache; base Llama 3 lacks native Ollama `tools` tag and runs noticeably slower "
                "on 16 GB DDR4 CPU compared to 3B–4B models."
            ),
        ),
    ]
