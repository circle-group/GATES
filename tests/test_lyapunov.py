import torch
import ifs_svd

def simple_kde(data_points, grid_points, bandwidth=None):
    """
    A simple Gaussian Kernel Density Estimation implementation using PyTorch.
    Returns the density values on the grid.
    """
    data_points = data_points.to(torch.float64)
    grid_points = grid_points.to(torch.float64)
    n = len(data_points)
    
    # Use Silverman's rule of thumb for bandwidth if not provided
    if bandwidth is None:
        std_dev = data_points.std()
        bandwidth = 1.06 * std_dev * (n ** -0.2)

    # Use broadcasting to efficiently compute kernels
    diff = grid_points.unsqueeze(1) - data_points.unsqueeze(0)
    kernels = torch.exp(-0.5 * (diff / bandwidth) ** 2)
    
    # Sum kernels for each grid point and normalize
    density = kernels.sum(dim=1) / (n * bandwidth * (2 * torch.pi)**0.5)
    return density

def compare_dimension_methods(svals, num_bins=100, num_grid_points=500, kde_bandwidth=None):
    """
    Takes a tensor of log-singular values and compares the three dimension
    calculation methods.

    Args:
        svals (torch.Tensor): A 1D tensor of log-singular values.
        num_bins (int): The number of bins to use for the histogram method.
        num_grid_points (int): The number of grid points for the smooth KDE method.
        kde_bandwidth (float, optional): Bandwidth for KDE. If None, it's estimated.
    """
    print("-" * 60)
    print(f"Comparing methods for a system with {len(svals)} exponents.")

    # --- 1. Original Discrete Method (Ground Truth) ---
    discrete_dim = ifs_svd.ifs.log_local_lyapunov_dimension(svals)
    print(f"\n1. Original Discrete Method Result: {discrete_dim:.4f}")

    # --- 2. Histogram Method ---
    # Create histogram from data
    min_val, max_val = svals.min().item(), svals.max().item()
    counts, bin_edges = torch.histogram(svals, bins=num_bins, range=(min_val, max_val))
    
    # Normalize counts to get a probability density
    total_count = len(svals)
    bin_width = bin_edges[1] - bin_edges[0]
    density_hist = counts / (total_count * bin_width)
    
    # To get a density of states rho(lambda), not a probability density p(lambda),
    # we scale by N. rho(lambda) = N * p(lambda)
    density_of_states_hist = density_hist * total_count

    hist_dim = ifs_svd.ifs.log_density_local_lyapunov_dimension(density_of_states_hist, bin_edges, mode="hist")
    hist_error = abs(hist_dim - discrete_dim)
    print(f"2. Histogram Method Result:         {hist_dim:.4f} (Error: {hist_error:.4f})")

    # --- 3. Smooth Grid (KDE) Method ---
    # Create a smooth grid and estimate density
    grid = torch.linspace(min_val, max_val, num_grid_points)
    density_kde = simple_kde(svals, grid, bandwidth=kde_bandwidth)

    # Scale to get density of states
    density_of_states_kde = density_kde * total_count
    
    smooth_dim = ifs_svd.ifs.log_density_local_lyapunov_dimension(density_of_states_kde, grid, mode="smooth")
    smooth_error = abs(smooth_dim - discrete_dim)
    print(f"3. Smooth Grid (KDE) Method Result: {smooth_dim:.4f} (Error: {smooth_error:.4f})")
    print("-" * 60)


if __name__ == '__main__':
    # Generate two sets of sample log-singular values for testing

    # --- TEST CASE 1: Expect a fractional dimension ---
    # A mix of positive and negative values, where the sum is likely negative.
    print("\n--- TEST CASE 1: FRACTIONAL DIMENSION ---")
    torch.manual_seed(42)
    positive_svals_1 = torch.randn(200) * 0.5 + 1.0  # Mean 1.0
    negative_svals_1 = torch.randn(300) * 0.8 - 1.5  # Mean -1.5 (more numerous)
    svals_1 = torch.cat((positive_svals_1, negative_svals_1))
    
    # Run comparison
    compare_dimension_methods(svals_1, num_bins=150, num_grid_points=1000)

    # --- TEST CASE 2: Expect the full dimension ---
    # Positive values strongly dominate, sum should be positive.
    print("\n--- TEST CASE 2: FULL DIMENSION ---")
    torch.manual_seed(0)
    positive_svals_2 = torch.randn(400) * 1.0 + 2.0  # Mean 2.0 (numerous)
    negative_svals_2 = torch.randn(100) * 0.5 - 0.5  # Mean -0.5
    svals_2 = torch.cat((positive_svals_2, negative_svals_2))
    
    # Run comparison
    compare_dimension_methods(svals_2, num_bins=150, num_grid_points=1000)