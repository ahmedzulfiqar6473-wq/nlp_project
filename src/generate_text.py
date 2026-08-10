"""
Phase 6 - Text Generation
Wraps GPT-2 for text generation, exposing greedy, beam-search,
top-k, and nucleus (top-p) sampling strategies.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class TextGenerator:
    def __init__(self, model_name="gpt2", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _generate(self, prompt, max_new_tokens=60, **gen_kwargs):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
                **gen_kwargs,
            )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

    def greedy(self, prompt, max_new_tokens=60):
        return self._generate(prompt, max_new_tokens, do_sample=False, num_beams=1)

    def beam_search(self, prompt, max_new_tokens=60, num_beams=5):
        return self._generate(
            prompt, max_new_tokens, do_sample=False,
            num_beams=num_beams, early_stopping=True,
        )

    def top_k_sampling(self, prompt, max_new_tokens=60, top_k=50, temperature=1.0):
        return self._generate(
            prompt, max_new_tokens, do_sample=True,
            top_k=top_k, temperature=temperature,
        )

    def nucleus_sampling(self, prompt, max_new_tokens=60, top_p=0.9, temperature=1.0):
        return self._generate(
            prompt, max_new_tokens, do_sample=True,
            top_p=top_p, top_k=0, temperature=temperature,
        )


if __name__ == "__main__":
    gen = TextGenerator("gpt2")
    prompt = "Artificial intelligence will"

    print("Greedy:      ", gen.greedy(prompt, max_new_tokens=30))
    print("Beam search: ", gen.beam_search(prompt, max_new_tokens=30, num_beams=4))
    print("Top-k:       ", gen.top_k_sampling(prompt, max_new_tokens=30, top_k=40))
    print("Nucleus:     ", gen.nucleus_sampling(prompt, max_new_tokens=30, top_p=0.9))
