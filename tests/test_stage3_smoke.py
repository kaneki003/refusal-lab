def test_stage3_fixtures_build(hf_qwen, tiny_tok):
    assert hf_qwen.config.num_key_value_heads == 2 and hf_qwen.config.num_attention_heads == 4
    assert len(tiny_tok) <= 300                                 # ids must fit the tiny model's vocabulary
    ids = tiny_tok("<|im_start|>user\nhi<|im_end|>", add_special_tokens=False).input_ids
    assert ids[0] == tiny_tok.convert_tokens_to_ids("<|im_start|>")