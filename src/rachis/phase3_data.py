"""Phase 3 Multi-Domain & Topic-Pivot Synthetic Corpus for Locality-Trained Semantic Paging."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

import torch

DOMAINS = (
    "outdoors_fishing",
    "cybersec_phishing",
    "python_data",
    "rust_systems",
    "linux_systemd",
    "arch_pacman",
    "cooking_nutrition",
    "math_logic",
)


# 40 deterministic domain-specific key->value facts per domain (320 total) so a small dense FFN
# hits capacity limits while sparse 16-expert MoEs can store domain knowledge cleanly.
_FACT_BANK: dict[str, list[tuple[str, str]]] = {
    dom: [(f"{dom[:4]}_key_{k:02d}", f"{dom[:4]}_val_{(k * 7 + idx * 13) % 97:02d}") for k in range(40)]
    for idx, dom in enumerate(DOMAINS)
}


def _gen_domain_segment(domain: str, rng: random.Random) -> str:
    fk1, fv1 = rng.choice(_FACT_BANK[domain])
    fk2, fv2 = rng.choice(_FACT_BANK[domain])
    fact_clause = f"lookup {fk1} => {fv1} ; verify {fk2} => {fv2} ."
    if domain == "outdoors_fishing":
        river = rng.choice(["Madison", "Deschutes", "Gallatin", "Henry_Fork", "Snake"])
        fish = rng.choice(["rainbow_trout", "brown_trout", "cutthroat", "brook_trout"])
        temp = rng.choice(["52F", "54F", "56F", "58F", "60F"])
        rod = rng.choice(["4wt", "5wt", "6wt"])
        fly = rng.choice(["pheasant_tail", "elk_hair_caddis", "adams_dry", "woolly_bugger"])
        knot = rng.choice(["palomar_knot", "improved_clinch", "surgeons_loop"])
        return (
            f"angler river {river} target {fish} water_temp {temp} rod {rod} fly_line floating . "
            f"tie {fly} using {knot} wet monofilament before cinching . {fact_clause}"
        )
    if domain == "cybersec_phishing":
        dom = rng.choice(["mail-auth.org", "sec-portal.net", "corp-login.io", "alert-hub.com"])
        ip = rng.choice(["198.51.100.14", "203.0.113.42", "192.0.2.88"])
        policy = rng.choice(["DMARC_reject", "DMARC_Strict_9", "quarantine_0.82"])
        auth = rng.choice(["SPF_fail", "DKIM_mismatch", "Return_Path_spoof"])
        return (
            f"security analyst inspect header {dom} source_ip {ip} finding {auth} . "
            f"enforce {policy} check d= cryptographic signature reject spoofed sender . {fact_clause}"
        )
    if domain == "python_data":
        col = rng.choice(["temp_c", "latency_ms", "error_rate", "packet_drop"])
        thresh = rng.choice(["2.5", "2.75", "3.0"])
        chunk = rng.choice(["10000", "25000", "50000"])
        return (
            f"import pandas as pd ; df = pd.read_csv ( 'events.csv' , chunksize = {chunk} ) . "
            f"hourly = df.resample ( '1h' ) [ '{col}' ] .mean ( ) ; z > {thresh} . {fact_clause}"
        )
    if domain == "rust_systems":
        struct_name = rng.choice(["RiverRow", "LogEntry", "MetricSample", "PacketFrame"])
        field = rng.choice(["temp_c: f64", "latency_us: u64", "bytes_read: usize"])
        buf = rng.choice(["65536", "32768", "131072"])
        return (
            f"use serde::Deserialize ; #[derive(Debug, Deserialize)] struct {struct_name} {{ ts: String , {field} }} "
            f"csv::ReaderBuilder::new ( ) .buffer_capacity ( {buf} ) .from_path ( path ) ? ; {fact_clause}"
        )
    if domain == "linux_systemd":
        svc = rng.choice(["nginx.service", "postgresql.service", "caddy.service", "rachis.service"])
        n_lines = rng.choice(["50", "100", "200"])
        flag = rng.choice(["--no-pager", "--since", "-p"])
        return (
            f"sudo systemctl daemon-reload ; sudo systemctl enable --now {svc} . "
            f"journalctl -u {svc} {flag} -n {n_lines} ; verify ExecStart Restart=on-failure . {fact_clause}"
        )
    if domain == "arch_pacman":
        pkg = rng.choice(["qalculate-gtk", "neovim", "ripgrep", "btop", "yay-bin"])
        timeout = rng.choice(["14", "15", "20"])
        return (
            f"arch linux sudo pacman -Syu install {pkg} ; check pacman -Qk PACMAN_MIRROR_TIMEOUT = {timeout} . "
            f"for AUR clone PKGBUILD run makepkg -si cleanly . {fact_clause}"
        )
    if domain == "cooking_nutrition":
        protein = rng.choice(["salmon_fillet", "chicken_breast", "ribeye_steak", "tofu_block"])
        temp = rng.choice(["125F", "135F", "165F", "400F"])
        oil = rng.choice(["grapeseed_oil", "avocado_oil", "ghee"])
        return (
            f"culinary prep pat {protein} dry preheat stainless skillet leidenfrost_test . "
            f"add {oil} sear 4_minutes pull internal_temp {temp} . {fact_clause}"
        )
    # math_logic
    d = rng.choice(["12", "18", "24", "30"])
    v1 = rng.choice(["12", "9", "6"])
    v2 = rng.choice(["6", "3", "5"])
    x = rng.randint(2, 9)
    y = x * 3 + 4
    return (
        f"logic distance {d} downstream {v1} upstream {v2} time = {d}/{v1} + {d}/{v2} . "
        f"equation 3 * {x} + 4 = {y} x = {x} . {fact_clause}"
    )


def _tokenize_raw(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_.\-:=/<>]+|[{}()\[\];,'\"?]", text)


class SimpleWordTokenizer:
    """Deterministic compact tokenizer built on the training corpus (vocab <= 2048)."""

    def __init__(self, texts: list[str], max_vocab: int = 2048) -> None:
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        counts: dict[str, int] = {}
        for txt in texts:
            for tok in _tokenize_raw(txt):
                counts[tok] = counts.get(tok, 0) + 1
        sorted_toks = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        vocab_list = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        for tok, _ in sorted_toks[: max_vocab - len(vocab_list)]:
            vocab_list.append(tok)
        self.itos = vocab_list
        self.stoi = {tok: i for i, tok in enumerate(vocab_list)}
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(tok, self.unk_id) for tok in _tokenize_raw(text)]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        specials = {self.pad_id, self.bos_id, self.eos_id} if skip_special_tokens else set()
        toks = [
            self.itos[int(i)] if 0 <= int(i) < len(self.itos) else self.unk_token
            for i in ids
            if int(i) not in specials
        ]
        text = " ".join(toks)
        return re.sub(r"\s+([.,;?!)\]])", r"\1", re.sub(r"([(\[])\s+", r"\1", text))

    def to_dict(self) -> dict:
        return {"itos": list(self.itos)}

    @classmethod
    def from_dict(cls, data: dict) -> "SimpleWordTokenizer":
        itos = [str(t) for t in data["itos"]]
        tok = cls.__new__(cls)
        tok.pad_token = "<pad>"
        tok.unk_token = "<unk>"
        tok.bos_token = "<bos>"
        tok.eos_token = "<eos>"
        tok.itos = itos
        tok.stoi = {t: i for i, t in enumerate(itos)}
        tok.pad_id = tok.stoi.get("<pad>", 0)
        tok.unk_id = tok.stoi.get("<unk>", 1)
        tok.bos_id = tok.stoi.get("<bos>", 2)
        tok.eos_id = tok.stoi.get("<eos>", 3)
        return tok


@dataclass
class Phase3Dataset:
    tokenizer: SimpleWordTokenizer
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    val_kinds: list[str]  # "single" or "pivot"
    val_domains: list[tuple[str, str]]


def build_phase3_dataset(
    train_samples: int = 1600,
    val_samples: int = 200,
    seq_len: int = 128,
    train_seed: int = 42,
    val_seed: int = 9999,
) -> Phase3Dataset:
    """Build deterministic single-domain and topic-pivot train/val splits."""
    rng_tr = random.Random(train_seed)
    raw_train: list[tuple[str, str]] = []
    for i in range(train_samples):
        if i % 4 != 3:
            # 75% single-domain sequences (multiple varied segments from the same domain)
            dom = DOMAINS[i % len(DOMAINS)]
            txt = " ".join(_gen_domain_segment(dom, rng_tr) for _ in range(4))
            raw_train.append((txt, "single"))
        else:
            # 25% two-segment topic-pivot sequences
            d1, d2 = rng_tr.sample(DOMAINS, 2)
            seg1 = " ".join(_gen_domain_segment(d1, rng_tr) for _ in range(2))
            seg2 = " ".join(_gen_domain_segment(d2, rng_tr) for _ in range(2))
            raw_train.append((f"{seg1} <eos> {seg2}", "pivot"))

    tokenizer = SimpleWordTokenizer([t for t, _ in raw_train], max_vocab=2048)

    def pack_sequence(text: str, force_pivot_half: bool = False, text_b: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if force_pivot_half and text_b is not None:
            half = seq_len // 2
            ids_a = [tokenizer.bos_id] + tokenizer.encode(text)[: half - 1]
            while len(ids_a) < half:
                ids_a.extend(tokenizer.encode(text))
            ids_a = ids_a[:half]
            ids_b = tokenizer.encode(text_b)[: (seq_len + 1 - half)]
            while len(ids_b) < (seq_len + 1 - half):
                ids_b.extend(tokenizer.encode(text_b))
            ids = ids_a + ids_b[: (seq_len + 1 - half)]
        else:
            ids = [tokenizer.bos_id] + tokenizer.encode(text)
            while len(ids) < seq_len + 1:
                ids.extend([tokenizer.eos_id] + tokenizer.encode(text))
            ids = ids[: seq_len + 1]
        t = torch.tensor(ids, dtype=torch.long)
        return t[:-1], t[1:]

    tr_xs, tr_ys = [], []
    for i, (txt, kind) in enumerate(raw_train):
        if kind == "pivot":
            part_a, part_b = txt.split(" <eos> ", 1)
            x, y = pack_sequence(part_a, force_pivot_half=True, text_b=part_b)
        else:
            x, y = pack_sequence(txt)
        tr_xs.append(x)
        tr_ys.append(y)

    rng_va = random.Random(val_seed)
    va_xs, va_ys, val_kinds, val_domains = [], [], [], []
    # 100 single-domain + 100 mid-sequence topic-pivot sequences
    for i in range(val_samples):
        if i < val_samples // 2:
            dom = DOMAINS[i % len(DOMAINS)]
            txt = " ".join(_gen_domain_segment(dom, rng_va) for _ in range(4))
            x, y = pack_sequence(txt)
            val_kinds.append("single")
            val_domains.append((dom, dom))
        else:
            d1, d2 = rng_va.sample(DOMAINS, 2)
            seg1 = " ".join(_gen_domain_segment(d1, rng_va) for _ in range(2))
            seg2 = " ".join(_gen_domain_segment(d2, rng_va) for _ in range(2))
            x, y = pack_sequence(seg1, force_pivot_half=True, text_b=seg2)
            val_kinds.append("pivot")
            val_domains.append((d1, d2))
        va_xs.append(x)
        va_ys.append(y)

    return Phase3Dataset(
        tokenizer=tokenizer,
        train_x=torch.stack(tr_xs),
        train_y=torch.stack(tr_ys),
        val_x=torch.stack(va_xs),
        val_y=torch.stack(va_ys),
        val_kinds=val_kinds,
        val_domains=val_domains,
    )
