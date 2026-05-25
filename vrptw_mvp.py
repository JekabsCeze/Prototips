import math
import time
import csv
import argparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

from ortools.constraint_solver import pywrapcp, routing_enums_pb2


@dataclass
class Customer:
    idx: int
    x: float
    y: float
    demand: int
    ready_time: int
    due_time: int
    service_time: int


@dataclass
class VRPTWInstance:
    name: str
    capacity: int
    depot_idx: int
    customers: List[Customer]  # includes depot as idx=0 in list
    max_vehicles: int


def euclid_distance(a: Customer, b: Customer) -> int:
    """Return integer distance (scaled) for OR-Tools."""
    return int(round(math.hypot(a.x - b.x, a.y - b.y)))


def parse_solomon_vrptw(path: str, max_vehicles: int = 50, service_scale: float = 1.0, tw_tighten: float = 1.0) -> VRPTWInstance:
    """
    Parse Solomon VRPTW format.
    Expected sections: header lines, then line with 'NUMBER CAPACITY' values,
    then a table with columns:
      CUST NO.  XCOORD  YCOORD  DEMAND  READY TIME  DUE DATE  SERVICE TIME
    We assume depot is customer 0 (first row in table after header row).
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    name = lines[0].split()[0]

    # Find the line containing two ints: number of vehicles and capacity.
    # In Solomon files it often appears after a line "VEHICLE" then "NUMBER CAPACITY".
    cap = None
    for i in range(len(lines) - 1):
        parts = lines[i].split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            # Heuristic: treat as "num_vehicles capacity" if next lines look like a table
            maybe_cap = int(parts[1])
            if maybe_cap > 0:
                cap = maybe_cap
                # We don't strictly need the vehicle count from file; we use max_vehicles.
                break
    if cap is None:
        raise ValueError("Could not find capacity in Solomon file. Check file format.")

    # Find table header line containing 'CUST' or 'CUST NO'
    header_idx = None
    for i, ln in enumerate(lines):
        if "CUST" in ln.upper() and "DEMAND" in ln.upper() and "READY" in ln.upper():
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Could not find customer table header. Check file format.")

    # Data lines follow after header line
    data_lines = []
    for ln in lines[header_idx + 1 :]:
        parts = ln.split()
        if len(parts) < 7:
            continue
        # First token should be customer number
        if not parts[0].isdigit():
            continue
        data_lines.append(parts)

    if not data_lines:
        raise ValueError("No customer rows parsed. Check file format.")

    customers: List[Customer] = []
    for parts in data_lines:
        # CUST NO, X, Y, DEMAND, READY, DUE, SERVICE
        idx = int(parts[0])
        x = float(parts[1])
        y = float(parts[2])
        demand = int(parts[3])
        ready = int(parts[4])
        due = int(parts[5])
        service = int(parts[6])
        if tw_tighten < 1.0 and idx != 0:
            width = max(0, due - ready)
            due = max(ready, ready + int(round(width * tw_tighten)))
        service_scaled = int(round(service * service_scale))
        customers.append(Customer(idx=idx, x=x, y=y, demand=demand,
                                  ready_time=ready, due_time=due, service_time=service))

    # Ensure depot is first and has idx=0
    customers.sort(key=lambda c: c.idx)
    if customers[0].idx != 0:
        # Some datasets use 1 as depot; adjust to 0-based internally
        # We'll remap indices to 0..n
        remap = {c.idx: i for i, c in enumerate(customers)}
        customers = [
            Customer(idx=remap[c.idx], x=c.x, y=c.y, demand=c.demand,
                     ready_time=c.ready_time, due_time=c.due_time, service_time=c.service_time)
            for c in customers
        ]
        customers.sort(key=lambda c: c.idx)

    instance = VRPTWInstance(
        name=name,
        capacity=cap,
        depot_idx=0,
        customers=customers,
        max_vehicles=max_vehicles
    )
    return instance


def compute_avg_tw_width(inst: VRPTWInstance) -> float:
    widths = []
    for c in inst.customers:
        if c.idx == inst.depot_idx:
            continue
        widths.append(max(0, c.due_time - c.ready_time))
    return sum(widths) / max(1, len(widths))


def choose_mode(inst: VRPTWInstance, time_budget_s: int = 60) -> str:
    """
    Simple ModeSelector:
      - Based on number of customers and average time-window width.
    """
    n = len(inst.customers) - 1
    avg_tw = compute_avg_tw_width(inst)

    if n <= 50:
        mode = "A"
    elif n <= 150:
        mode = "B"
    else:
        mode = "C"

    # If time windows are tight, force C (threshold heuristic)
    if avg_tw < 50:  # adjust if needed for your datasets
        mode = "C"

    return mode


def mode_config(mode: str) -> Dict[str, object]:
    """
    Define OR-Tools parameters for A/B/C modes.
    """
    if mode == "A":
        return {
            "time_limit_s": 10,
            "first_solution": routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
            "local_search": None,
        }
    if mode == "B":
        return {
            "time_limit_s": 60,
            "first_solution": routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
            "local_search": routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH,
        }
    # mode C
    return {
        "time_limit_s": 180,
        "first_solution": routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
        "local_search": routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH,
    }


def solve_vrptw_or_tools(
    inst: VRPTWInstance,
    cfg: Dict[str, object],
    seed: int = 1
) -> Tuple[bool, float, float, int]:
    """
    Returns: feasible, total_distance, runtime_s, vehicles_used
    """
    t0 = time.time()

    customers = inst.customers
    n_nodes = len(customers)
    n_vehicles = inst.max_vehicles
    depot = inst.depot_idx

    manager = pywrapcp.RoutingIndexManager(n_nodes, n_vehicles, depot)
    routing = pywrapcp.RoutingModel(manager)

    # Distance callback
    def distance_cb(from_idx: int, to_idx: int) -> int:
        i = manager.IndexToNode(from_idx)
        j = manager.IndexToNode(to_idx)
        return euclid_distance(customers[i], customers[j])

    dist_cb_idx = routing.RegisterTransitCallback(distance_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(dist_cb_idx)

    # Capacity dimension
    demands = [c.demand for c in customers]

    def demand_cb(from_idx: int) -> int:
        i = manager.IndexToNode(from_idx)
        return demands[i]

    demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(
        demand_cb_idx,
        0,  # no slack
        [inst.capacity] * n_vehicles,
        True,
        "Capacity"
    )

    # Time dimension: travel time + service time
    def time_cb(from_idx: int, to_idx: int) -> int:
        i = manager.IndexToNode(from_idx)
        j = manager.IndexToNode(to_idx)
        travel = euclid_distance(customers[i], customers[j])  # you can replace with a time matrix
        return travel + customers[i].service_time

    time_cb_idx = routing.RegisterTransitCallback(time_cb)
    routing.AddDimension(
        time_cb_idx,
        10_000,  # waiting slack allowed
        10_000,  # max time per vehicle (big enough)
        False,   # don't force start cumul to 0
        "Time"
    )
    time_dim = routing.GetDimensionOrDie("Time")

    # Apply time windows
    for c in customers:
        idx = manager.NodeToIndex(c.idx)
        time_dim.CumulVar(idx).SetRange(c.ready_time, c.due_time)

    # Depot time window (use depot's own ready/due if present)
    depot_c = customers[depot]
    for v in range(n_vehicles):
        start = routing.Start(v)
        end = routing.End(v)
        time_dim.CumulVar(start).SetRange(depot_c.ready_time, depot_c.due_time)
        time_dim.CumulVar(end).SetRange(depot_c.ready_time, depot_c.due_time)

    # Search parameters
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.time_limit.seconds = int(cfg["time_limit_s"])
    params.first_solution_strategy = cfg["first_solution"]
    if cfg["local_search"] is not None:
        params.local_search_metaheuristic = cfg["local_search"]
    params.log_search = False

    solution = routing.SolveWithParameters(params)
    runtime = time.time() - t0

    if solution is None:
        return False, float("inf"), runtime, 0

    # Compute total distance and vehicles used
    total_dist = 0
    vehicles_used = 0
    for v in range(n_vehicles):
        idx = routing.Start(v)
        if routing.IsEnd(solution.Value(routing.NextVar(idx))):
            # empty route (start goes directly to end)
            continue
        vehicles_used += 1
        while not routing.IsEnd(idx):
            next_idx = solution.Value(routing.NextVar(idx))
            total_dist += distance_cb(idx, next_idx)
            idx = next_idx

    return True, float(total_dist), runtime, vehicles_used


def run_experiment(instance_path: str, csv_out: str, max_vehicles: int = 50, service_scale: float = 1.0, tw_tighten: float = 1.0) -> None:
    inst = parse_solomon_vrptw(instance_path, max_vehicles=max_vehicles, service_scale=service_scale, tw_tighten=tw_tighten)

    # Reference (atskaites) config: choose something stable and fixed
    ref_cfg = {
        "time_limit_s": 60,
        "first_solution": routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
        "local_search": routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH,
    }

    # Run reference
    feasible_r, dist_r, rt_r, veh_r = solve_vrptw_or_tools(inst, ref_cfg, seed=1)

    # Run auto mode selection
    mode = choose_mode(inst)
    cfg = mode_config(mode)
    feasible_m, dist_m, rt_m, veh_m = solve_vrptw_or_tools(inst, cfg, seed=1)

    rows = [
        {
            "instance": inst.name,
            "approach": "Atskaites risinajums",
            "mode": "-",
            "feasible": feasible_r,
            "total_distance": dist_r if feasible_r else "",
            "runtime_s": round(rt_r, 3),
            "vehicles_used": veh_r,
        },
        {
            "instance": inst.name,
            "approach": "Automatiska rezima izvele",
            "mode": mode,
            "feasible": feasible_m,
            "total_distance": dist_m if feasible_m else "",
            "runtime_s": round(rt_m, 3),
            "vehicles_used": veh_m,
        },
    ]

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved results to {csv_out}")
    for r in rows:
        print(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True, help="Path to Solomon VRPTW instance file (txt).")
    ap.add_argument("--tw_tighten", type=float, default=1.0, help="Tighten time windows by shrinking due_time. Example: 0.9 makes windows 10 percent tighter.")
    ap.add_argument("--out", default="results.csv", help="Output CSV path.")
    ap.add_argument("--max_vehicles", type=int, default=50, help="Max vehicles for OR-Tools.")
    ap.add_argument(
    "--service_scale",
    type=float,
    default=1.0,
    help="Multiply all service times by this factor (e.g., 1.1 for +10 percent)."
)
    args = ap.parse_args()

    run_experiment(
    args.instance,
    args.out,
    max_vehicles=args.max_vehicles,
    service_scale=args.service_scale,
    tw_tighten=args.tw_tighten
)


if __name__ == "__main__":
    main()