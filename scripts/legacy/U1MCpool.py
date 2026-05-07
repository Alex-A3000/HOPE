import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool

# Constants
I = 1j  # Imaginary unit
identity = np.eye(2, dtype=np.complex128)

# Pauli matrices
pauli1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
pauli2 = np.array([[0, -I], [I, 0]], dtype=np.complex128)
pauli3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)

def generate_random_su2():
    a0, a1, a2, a3 = np.random.uniform(-0.5, 0.5, 4)
    norm_val = np.sqrt(a0**2 + a1**2 + a2**2 + a3**2)
    a0, a1, a2, a3 = a0/norm_val, a1/norm_val, a2/norm_val, a3/norm_val
    return a0 * identity + I * (a1 * pauli1 + a2 * pauli2 + a3 * pauli3)

def generate_small_random_su2(epsilon):
    a0, a1, a2, a3 = np.random.uniform(-0.5, 0.5, 4)
    norm_val = np.sqrt(a1**2 + a2**2 + a3**2)
    a0 = np.copysign(1.0, a0) * np.sqrt(1 - epsilon**2)
    a1, a2, a3 = a1/norm_val, a2/norm_val, a3/norm_val
    return a0 * identity + epsilon * I * (a1 * pauli1 + a2 * pauli2 + a3 * pauli3)

def apply_periodic_boundary(index, dir, lattice_size, strides, forward=True):
    pos_in_dir = (index // strides[dir]) % lattice_size
    if forward:
        pos_in_dir = (pos_in_dir + 1) % lattice_size
    else:
        pos_in_dir = (pos_in_dir - 1 + lattice_size) % lattice_size
    return index + (pos_in_dir - (index // strides[dir]) % lattice_size) * strides[dir]

def monte_carlo_step(lattice_field, lattice_size, beta, epsilon, strides, lattice_pbc):
    volume = lattice_field.shape[0]
    accepted_moves = 0
    for i in range(volume):
        for dir in range(4):  # 4D fixed
            new_link = generate_small_random_su2(epsilon) @ lattice_field[i, dir]
            gauge_sum = calculate_gauge_sum(i, dir, lattice_field, lattice_size, lattice_pbc)
            old_link = lattice_field[i, dir]
            delta_action = -0.5 * beta * np.real(np.trace((new_link - old_link) @ gauge_sum))
            if np.random.rand() < np.exp(-delta_action):
                lattice_field[i, dir] = new_link
                accepted_moves += 1
        
    return accepted_moves

def calculate_gauge_sum(index, dir, lattice_field, lattice_size, lattice_pbc):
    gauge_sum = np.zeros((2, 2), dtype=np.complex128)
    for orthogonal_dir in range(4):  # 4D fixed
        if orthogonal_dir != dir:
            gauge_sum += (lattice_field[lattice_pbc[index, dir], orthogonal_dir] @
                          lattice_field[lattice_pbc[index, orthogonal_dir], dir].conj().T @
                          lattice_field[index, orthogonal_dir].conj().T)
            neighbor_idx = lattice_pbc[index, orthogonal_dir + 4]
            gauge_sum += (lattice_field[lattice_pbc[neighbor_idx, dir], orthogonal_dir].conj().T @
                          lattice_field[neighbor_idx, dir].conj().T @
                          lattice_field[neighbor_idx, orthogonal_dir])
    return gauge_sum

def calculate_action(lattice_field, lattice_size, lattice_pbc):
    volume = lattice_field.shape[0]
    total_action = 0.0
    for i in range(volume):
        for mu in range(4):  # 4D fixed
            for nu in range(mu):
                plaquette = (lattice_field[i, mu] @
                             lattice_field[lattice_pbc[i, mu], nu] @
                             lattice_field[lattice_pbc[i, nu], mu].conj().T @
                             lattice_field[i, nu].conj().T)
                total_action += 0.5 * np.real(np.trace(identity - plaquette))
    return total_action / (volume * 6)  # 6 = (4 choose 2)

def compute_strides(lattice_size):
    strides = np.ones(4, dtype=np.int32)  # 4D fixed
    for i in range(1, 4):
        strides[i] = strides[i - 1] * lattice_size
    return strides

def run_simulation_for_params(params):
    beta, lattice_size, monte_carlo_steps, epsilon = params

    volume = lattice_size ** 4
    strides = compute_strides(lattice_size)
    lattice_pbc = precompute_lattice_pbc(lattice_size, volume, strides)
    lattice_field = np.array([[generate_random_su2() for _ in range(4)] for _ in range(volume)])

    action_list = []
    for step in range(monte_carlo_steps):
        monte_carlo_step(lattice_field, lattice_size, beta, epsilon, strides, lattice_pbc)
        action = calculate_action(lattice_field, lattice_size, lattice_pbc)
        action_list.append(action)

    avg_action = np.mean(action_list)
    return beta, lattice_size, avg_action

def precompute_lattice_pbc(lattice_size, volume, strides):
    lattice_pbc = np.zeros((volume, 8), dtype=np.int32)  # 8 = 2 * 4 directions
    for index in range(volume):
        for dir in range(4):  # 4D fixed
            lattice_pbc[index, dir] = apply_periodic_boundary(index, dir, lattice_size, strides, forward=True)
            lattice_pbc[index, dir + 4] = apply_periodic_boundary(index, dir, lattice_size, strides, forward=False)
    return lattice_pbc

def plot_2d(results):
    # Sort by lattice size and then by beta
    results = sorted(results, key=lambda x: (x[1], x[0]))
    lattice_sizes = sorted(list(set([r[1] for r in results])))
    
    for lattice_size in lattice_sizes:
        betas = [r[0] for r in results if r[1] == lattice_size]
        actions = [r[2] for r in results if r[1] == lattice_size]
        
        plt.plot(betas, actions,"o", label=f"Lattice Size = {lattice_size}")
    
    plt.xlabel('Beta')
    plt.ylabel('Average Action')
    plt.title('Action vs Beta for Different Lattice Sizes in 4D')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == '__main__':
    beta_values = np.linspace(0, 5, 30)  # Beta range
    lattice_sizes = [4,8]                # Different lattice sizes
    monte_carlo_steps = 10000            # Monte Carlo steps per beta value
    epsilon = 0.24                       # Small random fluctuation parameter

    # Create parameter combinations for pool processing
    params = [(beta, lattice_size, monte_carlo_steps, epsilon)
              for beta in beta_values for lattice_size in lattice_sizes]

    # Use Pool to parallelize simulation
    with Pool(4) as pool:
        results = pool.map(run_simulation_for_params, params)

    plot_2d(results)


