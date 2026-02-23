"""HuggingFace Transformers adapter for SAM-Bench evaluation.

Loads a local causal LM via AutoModelForCausalLM and generates
text predictions for benchmark tasks.
"""

from evaluation.adapters.base import BaseAdapter


class HuggingFaceAdapter(BaseAdapter):
    """Adapter for local HuggingFace transformer models.

    Args:
        model: Model name or path (e.g., 'meta-llama/Llama-2-7b-hf').
        device: Device string ('cuda', 'cpu', 'auto').
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature (0 = greedy).
        dtype: Model dtype ('float16', 'bfloat16', 'float32', 'auto').
    """

    def __init__(
        self,
        model: str = "",
        device: str = "auto",
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        dtype: str = "auto",
        **kwargs,
    ):
        self.model_name = model
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.dtype = dtype
        self._model = None
        self._tokenizer = None

    def setup(self) -> None:
        """Load model and tokenizer."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "auto": "auto",
        }
        torch_dtype = dtype_map.get(self.dtype, "auto")

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch_dtype,
            device_map=self.device,
        )
        self._model.eval()

    def teardown(self) -> None:
        """Free model from memory."""
        del self._model
        del self._tokenizer
        self._model = None
        self._tokenizer = None

    def generate(self, prompt: str) -> str:
        """Generate text from the loaded model."""
        import torch

        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Call setup() before generate(). Model not loaded.")

        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        # Decode only new tokens
        new_tokens = output_ids[0][input_len:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)
