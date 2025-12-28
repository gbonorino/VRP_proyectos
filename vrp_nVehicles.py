# Tomado de https://github.com/google/or-tools/blob/stable/ortools/constraint_solver/samples/vrp.py
# Opera con multiples vehiculos. Tidos parten y regresan a depot
# No hay repositorio
# Emplea datos de San Francisco (E:\Gustavo\Proy_en_prep\CursorGIRSU)

import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform    
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

df = pd.read_csv(r'C:\python_proy\SFcoordXY.csv')
array = df.to_numpy()
print(df.head())
# --- Using pdist for distances between all points ---
distance_matrix_ab = pdist(array, metric='euclidean')

mz_cuadrada=squareform(distance_matrix_ab)
#print("Distance Matrix (pdist):\n", mz_cuadrada)

depot_coord = (544639, 4164720)
dump_coord = (546375, 4186459)
# Try exact (tolerant) match first, then fall back to nearest point
mask = np.isclose(array[:, 0], depot_coord[0]) & np.isclose(array[:, 1], depot_coord[1])
indices = np.where(mask)[0]
if indices.size > 0:
    depot_index = int(indices[0])
    print(f"Found depot at row index {depot_index}, coordinates {array[depot_index]}")
else:
    # No exact match: use nearest point
    dists = np.linalg.norm(array - np.array(depot_coord), axis=1)
    depot_index = int(np.argmin(dists))
    print(f"No exact match for depot {depot_coord}; using nearest index {depot_index} with coords {array[depot_index]} and distance {dists[depot_index]:.3f}")


def create_data_model():
    """Stores the data for the problem."""
    data = {}
    data["distance_matrix"] = np.rint(mz_cuadrada).astype(int).tolist()
    data["num_vehicles"] = 4
    data["depot"] = int(depot_index)
    return data
#    print(depot_index) # OK

# [START solution_printer]
def print_solution(data, manager, routing, solution):
    """Prints solution on console."""
    print(f"Objective: {solution.ObjectiveValue()}")
    max_route_distance = 0
    for vehicle_id in range(data["num_vehicles"]):
        if not routing.IsVehicleUsed(solution, vehicle_id):
            continue
        index = routing.Start(vehicle_id)
        plan_output = f"Route for vehicle {vehicle_id}:\n"
        route_distance = 0
        while not routing.IsEnd(index):
            plan_output += f" {manager.IndexToNode(index)} -> "
            previous_index = index
            index = solution.Value(routing.NextVar(index))
            route_distance += routing.GetArcCostForVehicle(
                previous_index, index, vehicle_id
            )
        plan_output += f"{manager.IndexToNode(index)}\n"
        plan_output += f"Distance of the route: {route_distance} m\n"
        print(plan_output)
        max_route_distance = max(route_distance, max_route_distance)
    print(f"Maximum of the route distances: {max_route_distance} m")
    # [END solution_printer]


def main():
    """Entry point of the program."""
    # Instantiate the data problem.
    # [START data]
    data = create_data_model()
    # [END data]

    # Create the routing index manager.
    # [START index_manager]
    manager = pywrapcp.RoutingIndexManager(
        len(data["distance_matrix"]), data["num_vehicles"], data["depot"]
    )
    # [END index_manager]

    # Create Routing Model.
    # [START routing_model]
    routing = pywrapcp.RoutingModel(manager)

    # [END routing_model]

    # [START transit_callback]
    def distance_callback(from_index, to_index):
        """Returns the distance between the two nodes."""
        # Convert from routing variable Index to distance matrix NodeIndex.
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(data["distance_matrix"][from_node][to_node])

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    # [END transit_callback]

    # Define cost of each arc.
    # [START arc_cost]
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
    # [END arc_cost]

    # Add Distance constraint.
    dimension_name = "Distance"
    routing.AddDimension(
        transit_callback_index,
        0,  # no slack
        300000,  # vehicle maximum travel distance
        True,  # start cumul to zero
        dimension_name,
    )
    distance_dimension = routing.GetDimensionOrDie(dimension_name)
    distance_dimension.SetGlobalSpanCostCoefficient(100)


    # Setting first solution heuristic.
    # [START parameters]
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    # [END parameters]

    # Solve the problem.
    # [START solve]
    solution = routing.SolveWithParameters(search_parameters)
    # [END solve]

    # Print solution on console.
    # [START print_solution]
    if solution:
        print_solution(data, manager, routing, solution)
    else:
        print("No solution found !")
    # [END print_solution]


if __name__ == "__main__":
    main()
# [END program]