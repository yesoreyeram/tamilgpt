from tamilgpt.tokenizer import ByteTokenizer


def test_roundtrip_unicode():
    tokenizer = ByteTokenizer()
    value = "தமிழ் சினிமா — Roja 1992"
    ids = tokenizer.encode(value)
    assert all(0 <= i < 256 for i in ids)
    assert tokenizer.decode(ids) == value


def test_special_ids_are_disjoint_from_byte_vocabulary():
    tokenizer = ByteTokenizer()
    assert {tokenizer.pad, tokenizer.bos, tokenizer.eos} == {256, 257, 258}
    assert tokenizer.prompt("Roja?")[0] == tokenizer.bos
