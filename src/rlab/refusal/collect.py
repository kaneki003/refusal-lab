"""Record the residual stream of many prompts at the last few token positions."""
import torch


def collect_resid(model, ids_list, k):
    """For every prompt (a [1, T] tensor, with T >= k) run the model and keep the stream ENTERING each block
    at the last k positions. Returns a float tensor [N, n_layer, k, d_model].
    Position index j in 0..k-1 is token number T-k+j; j = k-1 is the very last token."""
    names = [f"blocks.{l}.hook_resid_pre" for l in range(model.cfg.n_layer)]
    rows = []
    for ids in ids_list:
        if ids.shape[1] < k:
            raise ValueError(f"prompt has only {ids.shape[1]} tokens, need at least {k}")
        _, cache = model.run_with_cache(ids, names=names)
        rows.append(torch.stack([cache[n][0, -k:] for n in names]))      # [L, k, D]
    return torch.stack(rows)                                                # [N, L, k, D]