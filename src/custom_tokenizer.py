"""
Phase 2 - Tokenization
A from-scratch Byte-Pair Encoding (BPE) tokenizer, plus a thin wrapper
around HuggingFace's WordPiece tokenizer for production use.
"""

import re
from collections import defaultdict, Counter


class BPETokenizer:
    """
    Minimal BPE tokenizer trained on a text corpus, built from scratch
    to demonstrate how subword tokenization works under the hood.
    """

    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.merges = {}          # (tokenA, tokenB) -> merged_token
        self.vocab = {}           # token -> id
        self.special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

    @staticmethod
    def _word_to_symbols(word):
        # represent a word as characters + end-of-word marker
        return list(word) + ["</w>"]

    def _get_pair_counts(self, corpus_symbols):
        pairs = Counter()
        for symbols, freq in corpus_symbols.items():
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs

    def _merge_pair(self, pair, corpus_symbols):
        new_corpus = {}
        bigram = " ".join(pair)
        replacement = "".join(pair)
        for symbols, freq in corpus_symbols.items():
            sym_str = " ".join(symbols)
            sym_str = sym_str.replace(bigram, replacement)
            new_corpus[tuple(sym_str.split(" "))] = freq
        return new_corpus

    def train(self, texts):
        """Learns BPE merges from a list of raw text strings."""
        word_freq = Counter()
        for text in texts:
            for word in re.findall(r"\w+|[^\w\s]", text.lower()):
                word_freq[word] += 1

        corpus_symbols = {
            tuple(self._word_to_symbols(w)): f for w, f in word_freq.items()
        }

        # start vocab with all base characters + special tokens
        base_chars = set()
        for symbols in corpus_symbols:
            base_chars.update(symbols)
        vocab = list(self.special_tokens) + sorted(base_chars)

        num_merges = max(0, self.vocab_size - len(vocab))
        for _ in range(num_merges):
            pairs = self._get_pair_counts(corpus_symbols)
            if not pairs:
                break
            best_pair = max(pairs, key=pairs.get)
            corpus_symbols = self._merge_pair(best_pair, corpus_symbols)
            merged_token = "".join(best_pair)
            self.merges[best_pair] = merged_token
            if merged_token not in vocab:
                vocab.append(merged_token)

        self.vocab = {tok: i for i, tok in enumerate(vocab)}
        return self

    def _apply_merges(self, symbols):
        symbols = list(symbols)
        while True:
            pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]
            merge_candidates = [p for p in pairs if p in self.merges]
            if not merge_candidates:
                break
            pair = merge_candidates[0]
            idx = pairs.index(pair)
            symbols = symbols[:idx] + [self.merges[pair]] + symbols[idx + 2:]
        return symbols

    def tokenize(self, text):
        tokens = []
        for word in re.findall(r"\w+|[^\w\s]", text.lower()):
            symbols = self._word_to_symbols(word)
            tokens.extend(self._apply_merges(symbols))
        return tokens

    def encode(self, text):
        tokens = self.tokenize(text)
        unk_id = self.vocab.get("[UNK]", 1)
        return [self.vocab.get(tok, unk_id) for tok in tokens]

    def decode(self, ids):
        id_to_tok = {i: t for t, i in self.vocab.items()}
        tokens = [id_to_tok.get(i, "[UNK]") for i in ids]
        text = "".join(tokens).replace("</w>", " ").strip()
        return text


def demo():
    corpus = [
        "transformers are powerful models for natural language processing",
        "the transformer architecture uses self attention",
        "attention is all you need for sequence modeling",
    ]
    tok = BPETokenizer(vocab_size=120).train(corpus)
    sample = "transformers use attention"
    ids = tok.encode(sample)
    print("Tokens:", tok.tokenize(sample))
    print("IDs:", ids)
    print("Decoded:", tok.decode(ids))


if __name__ == "__main__":
    demo()
