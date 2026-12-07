"""Activation patching: paste an activation from one run into another and see what changes."""
import torch


def logit_diff(logits, correct_id, wrong_id, position=-1):
    """logit(correct) - logit(wrong) at one position. Shape [B]."""
    return logits[:, position, correct_id] - logits[:, position, wrong_id]


def _patched_logits(model, corrupted_tokens, hook_name, clean_act, positions):
    def hook(x, hook_point):
        if positions is None:
            return clean_act
        if x.dim() != 3:
            raise ValueError(
                f"`positions` only works for hooks shaped [batch, position, features]; "
                f"{hook_name} has shape {tuple(x.shape)}"
            )
        x = x.clone()
        x[:, positions] = clean_act[:, positions]
        return x

    with model.hooks({hook_name: hook}):
        return model(corrupted_tokens)


@torch.no_grad()
def patch_run(model, clean_tokens, corrupted_tokens, hook_name, positions=None):
    """Run the CORRUPTED prompt, but at `hook_name` use the activation from the CLEAN run.
    positions=None patches every position; or give an int, a list of ints, or a slice.
    Returns logits [B, T, V]."""
    if clean_tokens.shape != corrupted_tokens.shape:
        raise ValueError("clean and corrupted prompts must have the same number of tokens")
    _, clean_cache = model.run_with_cache(clean_tokens, names=[hook_name])
    return _patched_logits(model, corrupted_tokens, hook_name, clean_cache[hook_name], positions)


@torch.no_grad()
def patching_sweep(model, clean_tokens, corrupted_tokens, correct_id, wrong_id,
                   template="blocks.{layer}.hook_resid_pre"):
    """Patch ONE (layer, position) at a time and record the logit difference at the last position.
    Returns (grid [n_layer, T], clean_logit_diff, corrupted_logit_diff)."""
    if clean_tokens.shape != corrupted_tokens.shape:
        raise ValueError("clean and corrupted prompts must have the same number of tokens")
    L, T = model.cfg.n_layer, clean_tokens.shape[1]
    names = [template.format(layer=i) for i in range(L)]
    clean_logits, clean_cache = model.run_with_cache(clean_tokens, names=names)
    corrupted_logits = model(corrupted_tokens)
    grid = torch.zeros(L, T)
    for layer in range(L):
        for pos in range(T):
            logits = _patched_logits(model, corrupted_tokens, names[layer], clean_cache[names[layer]], [pos])
            grid[layer, pos] = logit_diff(logits, correct_id, wrong_id).mean()
    return (grid,
            logit_diff(clean_logits, correct_id, wrong_id).mean().item(),
            logit_diff(corrupted_logits, correct_id, wrong_id).mean().item())


def normalize_patching(grid, clean_ld, corrupted_ld):
    """Rescale so that 0 = 'no better than the corrupted run' and 1 = 'as good as the clean run'."""
    return (grid - corrupted_ld) / (clean_ld - corrupted_ld)