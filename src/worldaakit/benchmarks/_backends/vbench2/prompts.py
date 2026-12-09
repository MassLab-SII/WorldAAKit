"""Pinned official full-list assets; metadata repeats prompts across dimensions."""
from hashlib import sha256


REVISION = "fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490"
METADATA = "VBench2_full_info.json"
RAW = "prompts/VBench2_full_text.txt"
AUGMENTED = {
    "wanx_aug": "prompts/prompt_aug/Wanx_full_text_aug.txt",
    "vbench2_aug": "prompts/prompt_aug/VBench2_full_text_aug.txt",
}
SHA256 = {
    METADATA: "115e54e02ffbeee118ffe598fb497e9a4e40232a4ac4e0a3fd4e33867590a272",
    RAW: "7d5e2e955339c9ee9f26e7116765155bb93b67eb222f716c23827d777b301261",
    AUGMENTED["wanx_aug"]: "75fce9df4d7e6ec7cd298989132248ecc49b79d913368b3e5a1c07422d697962",
    AUGMENTED["vbench2_aug"]: "dbda586d421c0e0df196be0e64a6a9a159383bd917f499ddcee4ff2507eb1544",
}


def verify(relative, content):
    if sha256(content).hexdigest() != SHA256[relative]:
        raise ValueError(f"VBench2 SHA-256 mismatch: {relative} (expected revision {REVISION})")


def generation_prompts(files, rows, variant):
    raw_texts = {row["prompt_en"] for row in rows}
    if variant == "raw":
        return {text: text for text in raw_texts}

    def lines(relative):
        path = files[relative]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path} for {variant}. See docs/en/benchmarks/vbench2.md#data")
        content = path.read_bytes()
        verify(relative, content)
        return content.decode("utf-8").splitlines()

    mapping = dict(zip(lines(RAW), lines(AUGMENTED[variant]), strict=True))
    missing = raw_texts - mapping.keys()
    if missing:
        raise ValueError(f"VBench2 {variant} lacks a mapping for metadata prompt: {min(missing)!r}")
    return mapping
