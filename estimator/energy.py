"""Energy (kWh) and emissions (kg CO2e) calculations."""

# Grid carbon intensity, g per kWh. Ember life-cycle values (2025 or latest year), as
# mapped by projetcelsius.com/en/ai; "India (CEA)" is CEA CO2 Baseline Database v22.0,
# FY 2025-26 (CO2 only, combustion basis), taken from a secondary summary. Update yearly.
GRID_INTENSITY = {
    "India": 670, "India (CEA, CO2 only)": 675, "World average": 458, "China": 525,
    "United States": 384, "United Kingdom": 217, "Germany": 330, "France": 41,
    "Canada": 191, "Japan": 477, "Australia": 525, "Brazil": 110, "Sweden": 35,
    "Norway": 28, "Poland": 589, "South Africa": 699,
}
RAM_W_PER_GB = 0.375          # common rule-of-thumb for DRAM power
IDLE_FRACTION = 0.10          # share of TDP drawn by an idle chip
DEFAULT_PUE = {"Laptop / desktop": 1.0, "Cloud data centre": 1.2, "On-premise server room": 1.6}


def chip_power(tdp_w, utilisation):
    """Linear power model between idle and TDP. utilisation is 0-1."""
    u = min(max(utilisation, 0.0), 1.0)
    return tdp_w * (IDLE_FRACTION + (1 - IDLE_FRACTION) * u)


def energy_from_specs(hours, cpu_tdp_w, cpu_util, ram_gb, gpu_tdp_w=0, gpu_count=0,
                      gpu_util=0.0, pue=1.0):
    """Estimate energy from hardware specs. Returns kWh per component and total."""
    if hours < 0 or pue < 1:
        raise ValueError("hours must be >= 0 and PUE must be >= 1")
    cpu = chip_power(cpu_tdp_w, cpu_util) * hours / 1000
    gpu = chip_power(gpu_tdp_w, gpu_util) * gpu_count * hours / 1000
    ram = ram_gb * RAM_W_PER_GB * hours / 1000
    total = (cpu + gpu + ram) * pue
    return {"cpu_kwh": cpu, "gpu_kwh": gpu, "ram_kwh": ram,
            "overhead_kwh": total - (cpu + gpu + ram), "energy_kwh": total}


def co2_kg(energy_kwh, intensity_g_per_kwh):
    if energy_kwh < 0 or intensity_g_per_kwh < 0:
        raise ValueError("energy and intensity must be non-negative")
    return energy_kwh * intensity_g_per_kwh / 1000


def equivalents(kg):
    """Illustrative comparisons using rounded, approximate factors."""
    return {
        "km driven (petrol car)": kg / 0.17,
        "smartphone charges": kg / 0.012,
        "tree-years to absorb": kg / 21,
    }
