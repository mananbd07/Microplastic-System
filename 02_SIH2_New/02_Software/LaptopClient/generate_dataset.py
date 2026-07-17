import numpy as np
import pandas as pd
import time

def generate_data(num_samples=5000000):
    print(f"Generating {num_samples} samples of realistic synthetic AS7265x data for 6 classes...")
    start_time = time.time()
    
    # Classes: 0: Clean Water, 1: Chlorophyll, 2: PE, 3: PP, 4: PET, 5: PS
    y = np.random.choice([0, 1, 2, 3, 4, 5], size=num_samples)
    
    # Vectorized generation for blazing fast performance
    # Base water spectrum with much higher baseline noise
    base = np.random.normal(30, 15, (num_samples, 18))
    base[:, 0:6] += np.random.normal(20, 10, (num_samples, 6))
    base[:, 12:18] -= np.random.normal(15, 10, (num_samples, 6))
    
    # Simulate different lighting conditions and turbidity (multiplier from 0.4 to 1.5)
    lighting_multiplier = np.random.uniform(0.4, 1.5, (num_samples, 1))
    
    X = np.zeros((num_samples, 18))
    
    # 0: Clean water
    mask0 = (y == 0)
    X[mask0] = (base[mask0] + np.random.normal(0, 10, (np.sum(mask0), 18))) * lighting_multiplier[mask0]
    
    # 1: Chlorophyll
    mask1 = (y == 1)
    chloro_sig = np.copy(base[mask1])
    chloro_sig[:, 0:3] -= np.random.normal(10, 8, (np.sum(mask1), 3))  # absorb blue
    chloro_sig[:, 9:11] -= np.random.normal(15, 8, (np.sum(mask1), 2)) # absorb red
    chloro_sig[:, 6] += np.random.normal(15, 15, np.sum(mask1))        # reflect green
    chloro_sig[:, 12] += np.random.normal(20, 15, np.sum(mask1))       # red edge
    X[mask1] = (chloro_sig + np.random.normal(0, 12, (np.sum(mask1), 18))) * lighting_multiplier[mask1]

    # 2: PE (Polyethylene)
    mask2 = (y == 2)
    pe_sig = np.copy(base[mask2])
    pe_sig[:, 0:10] += np.random.normal(30, 20, (np.sum(mask2), 10)) # High visible scattering
    pe_sig[:, 16:18] -= np.random.normal(10, 8, (np.sum(mask2), 2))  # Slight absorption near 900-940nm
    X[mask2] = (pe_sig + np.random.normal(0, 15, (np.sum(mask2), 18))) * lighting_multiplier[mask2]

    # 3: PP (Polypropylene)
    mask3 = (y == 3)
    pp_sig = np.copy(base[mask3])
    pp_sig[:, 0:10] += np.random.normal(25, 20, (np.sum(mask3), 10)) # Similar visible scattering
    pp_sig[:, 15:17] -= np.random.normal(12, 8, (np.sum(mask3), 2))  # Shifted NIR dip
    X[mask3] = (pp_sig + np.random.normal(0, 15, (np.sum(mask3), 18))) * lighting_multiplier[mask3]

    # 4: PET (Polyethylene Terephthalate)
    mask4 = (y == 4)
    pet_sig = np.copy(base[mask4])
    pet_sig[:, 0] -= np.random.normal(15, 10, np.sum(mask4))         # UV/low-Blue absorption
    pet_sig[:, 1:18] += np.random.normal(10, 15, (np.sum(mask4), 17))# Baseline shift across rest
    X[mask4] = (pet_sig + np.random.normal(0, 15, (np.sum(mask4), 18))) * lighting_multiplier[mask4]

    # 5: PS (Polystyrene)
    mask5 = (y == 5)
    ps_sig = np.copy(base[mask5])
    ps_sig[:, 0:2] -= np.random.normal(20, 10, (np.sum(mask5), 2))   # Stronger UV/Blue absorption
    ps_sig[:, 5:15] += np.random.normal(15, 15, (np.sum(mask5), 10)) # Different scattering profile
    X[mask5] = (ps_sig + np.random.normal(0, 15, (np.sum(mask5), 18))) * lighting_multiplier[mask5]
            
    # Ensure no negative values (sensor reads positive counts)
    X = np.clip(X, 0, 65535)
    
    columns = [f'Band_{i}' for i in range(1, 19)]
    df = pd.DataFrame(X, columns=columns)
    df['Label'] = y
    
    df.to_csv('synthetic_spectro_data.csv', index=False)
    print(f"Dataset generated in {time.time() - start_time:.2f} seconds and saved to synthetic_spectro_data.csv")

if __name__ == '__main__':
    # 5 Million rows for a very long training session
    generate_data(5000000)
