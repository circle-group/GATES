import torch

def batched_hessian(hess_fn, x_t, y_t, b=1000):
    N = x_t.shape[0]
    assert y_t.shape[0] == N
    H_total = None
    l_total = 0
    n_batches = 0
    for i in range(0, N, b):
        start_id = i 
        end_id = min(i+b, N)
        length = end_id - start_id

        H = hess_fn(x_t[start_id:end_id], y_t[start_id:end_id])
        if H_total is None:
            H_total = H.to(torch.float64)
        else:
            H_total += H.to(torch.float64)
        l_total += length
        n_batches += 1
    assert N == l_total
    assert n_batches * b == N
    return H_total / n_batches