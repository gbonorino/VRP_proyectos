#!/usr/bin/env python3
# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# [START program]
"""Capacited Vehicles Routing Problem (CVRP).
Se agrego un nodo repositorio para descargar la carga del vehiculo.
El nodo repositorio tiene una demanda negativa igual a la capacidad del vehiculo.
Funciona OK. 
Regresa a la Base. 
Muestra la visita al dump en la ruta. 
Visita el dump cuando colmata capacidad.


Pero: regresa a la base con carga.

"""

# [START import]
import numpy as np
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

# [END import]


# [START data_model]
def create_data_model():
    """ Stores the data for the problem."""
    data = {} # Nodo dump agregado. 
    data["distance_matrix"] = [ # Distancia entre todos los nodos
        # fmt: off 
      [0, 548, 776, 696, 582, 274, 502, 194, 308, 194, 536, 502, 388, 354, 468, 776, 662, 400],
      [548, 0, 684, 308, 194, 502, 730, 354, 696, 742, 1084, 594, 480, 674, 1016, 868, 1210, 600],
      [776, 684, 0, 992, 878, 502, 274, 810, 468, 742, 400, 1278, 1164, 1130, 788, 1552, 754, 500],
      [696, 308, 992, 0, 114, 650, 878, 502, 844, 890, 1232, 514, 628, 822, 1164, 560, 1358, 550],
      [582, 194, 878, 114, 0, 536, 764, 388, 730, 776, 1118, 400, 514, 708, 1050, 674, 1244, 450],
      [274, 502, 502, 650, 536, 0, 228, 308, 194, 240, 582, 776, 662, 628, 514, 1050, 708, 350],
      [502, 730, 274, 878, 764, 228, 0, 536, 194, 468, 354, 1004, 890, 856, 514, 1278, 480, 450],
      [194, 354, 810, 502, 388, 308, 536, 0, 342, 388, 730, 468, 354, 320, 662, 742, 856, 300],
      [308, 696, 468, 844, 730, 194, 194, 342, 0, 274, 388, 810, 696, 662, 320, 1084, 514, 400],
      [194, 742, 742, 890, 776, 240, 468, 388, 274, 0, 342, 536, 422, 388, 274, 810, 468, 350],
      [536, 1084, 400, 1232, 1118, 582, 354, 730, 388, 342, 0, 878, 764, 730, 388, 1152, 354, 500],
      [502, 594, 1278, 514, 400, 776, 1004, 468, 810, 536, 878, 0, 114, 308, 650, 274, 844, 600],
      [388, 480, 1164, 628, 514, 662, 890, 354, 696, 422, 764, 114, 0, 194, 536, 388, 730, 550],
      [354, 674, 1130, 822, 708, 628, 856, 320, 662, 388, 730, 308, 194, 0, 342, 422, 536, 500],
      [468, 1016, 788, 1164, 1050, 514, 514, 662, 320, 274, 388, 650, 536, 342, 0, 764, 194, 450],
      [776, 868, 1552, 560, 674, 1050, 1278, 742, 1084, 810, 1152, 274, 388, 422, 764, 0, 798, 650],
      [662, 1210, 754, 1358, 1244, 708, 480, 856, 514, 468, 354, 844, 730, 536, 194, 798, 0, 500],
      [400, 600, 500, 550, 450, 350, 450, 300, 400, 350, 500, 600, 550, 500, 450, 650, 500, 0], 
        # fmt: on
    ]
# Matriz de distancia sin el nodo dump
    # data["distance_matrix"] = [
    #     # fmt: off
    #   [0, 548, 776, 696, 582, 274, 502, 194, 308, 194, 536, 502, 388, 354, 468, 776, 662],
    #   [548, 0, 684, 308, 194, 502, 730, 354, 696, 742, 1084, 594, 480, 674, 1016, 868, 1210],
    #   [776, 684, 0, 992, 878, 502, 274, 810, 468, 742, 400, 1278, 1164, 1130, 788, 1552, 754],
    #   [696, 308, 992, 0, 114, 650, 878, 502, 844, 890, 1232, 514, 628, 822, 1164, 560, 1358],
    #   [582, 194, 878, 114, 0, 536, 764, 388, 730, 776, 1118, 400, 514, 708, 1050, 674, 1244],
    #   [274, 502, 502, 650, 536, 0, 228, 308, 194, 240, 582, 776, 662, 628, 514, 1050, 708],
    #   [502, 730, 274, 878, 764, 228, 0, 536, 194, 468, 354, 1004, 890, 856, 514, 1278, 480],
    #   [194, 354, 810, 502, 388, 308, 536, 0, 342, 388, 730, 468, 354, 320, 662, 742, 856],
    #   [308, 696, 468, 844, 730, 194, 194, 342, 0, 274, 388, 810, 696, 662, 320, 1084, 514],
    #   [194, 742, 742, 890, 776, 240, 468, 388, 274, 0, 342, 536, 422, 388, 274, 810, 468],
    #   [536, 1084, 400, 1232, 1118, 582, 354, 730, 388, 342, 0, 878, 764, 730, 388, 1152, 354],
    #   [502, 594, 1278, 514, 400, 776, 1004, 468, 810, 536, 878, 0, 114, 308, 650, 274, 844],
    #   [388, 480, 1164, 628, 514, 662, 890, 354, 696, 422, 764, 114, 0, 194, 536, 388, 730],
    #   [354, 674, 1130, 822, 708, 628, 856, 320, 662, 388, 730, 308, 194, 0, 342, 422, 536],
    #   [468, 1016, 788, 1164, 1050, 514, 514, 662, 320, 274, 388, 650, 536, 342, 0, 764, 194],
    #   [776, 868, 1552, 560, 674, 1050, 1278, 742, 1084, 810, 1152, 274, 388, 422, 764, 0, 798],
    #   [662, 1210, 754, 1358, 1244, 708, 480, 856, 514, 468, 354, 844, 730, 536, 194, 798, 0],
    #     # fmt: on
    # ]
      
    # [START demands_capacities]
# Las siguientes lineas son para el caso de demandas iguales a 1 para todos los nodos
# Y para implementar con San Francisco.
#    demandas = np.ones(207)
#    demandas = demandas.tolist()

# Agrego nodo para repositorio
    data["dump_node"] = 17

# Agrego demanda negativa para el nodo de repositorio
# Que no sea mayor que la capacidad del vehiculo
    data["demands"] = [0, 1, 1, 2, 4, 2, 4, 8, 8, 1, 2, 1, 2, 4, 4, 8, 8, -25]

    data["vehicle_capacities"] = [25, 15, 15, 25]
    # [END demands_capacities]
    data["num_vehicles"] = 4
    data["depot"] = 0

# # Verificacion si la matriz es cuadrada y si la cantidad de nodos es igual a la cantidad de demandas
# # Al final de create_data_model(), agregar verificación:
#     print(f"Verificación: Matriz tiene {len(data['distance_matrix'])} nodos")
#     print(f"Verificación: Demandas tiene {len(data['demands'])} elementos")
#     assert len(data['distance_matrix']) == len(data['demands']), "Error: La matriz y demandas tienen tamaños diferentes!"
#     assert all(len(row) == len(data['distance_matrix']) for row in data['distance_matrix']), "Error: La matriz no es cuadrada!"


    return data

# [END data_model]


# [START solution_printer]
def print_solution(data, manager, routing, solution):
    """Prints solution on console."""
    print(f"Objective: {solution.ObjectiveValue()}")
    total_distance = 0
    total_load = 0
    capacity_dimension = routing.GetDimensionOrDie("Capacity")
    
    for vehicle_id in range(data["num_vehicles"]):
        if not routing.IsVehicleUsed(solution, vehicle_id):
            continue
        index = routing.Start(vehicle_id)
        plan_output = f"Route for vehicle {vehicle_id}:\n"
        route_distance = 0
        route_load = 0
        
        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            
            # Obtener la capacidad acumulada real desde la dimensión
            cumul_var = capacity_dimension.CumulVar(index)
            actual_capacity = solution.Value(cumul_var)
            
            # Mostrar el nodo con información de carga
            if node_index == data["dump_node"]:
                plan_output += f" {node_index}(DUMP) Load({route_load} -> 0) [Capacity: {actual_capacity}] -> "
                route_load = 0  # Resetear la carga después del dump
            else:
                route_load += data["demands"][node_index]
                plan_output += f" {node_index} Load({route_load}) [Capacity: {actual_capacity}] -> "
            
            previous_index = index
            index = solution.Value(routing.NextVar(index))
            route_distance += routing.GetArcCostForVehicle(
                previous_index, index, vehicle_id
            )
        
        # Mostrar el nodo final (depot)
        node_index = manager.IndexToNode(index)
        final_cumul = capacity_dimension.CumulVar(index)
        final_capacity = solution.Value(final_cumul)
        
        plan_output += f" {node_index}(DEPOT) Load({route_load}) [Final Capacity: {final_capacity}]\n"
        plan_output += f"Distance of the route: {route_distance} m\n"
        plan_output += f"Load of the route: {route_load}\n"
        print(plan_output)
        total_distance += route_distance
        total_load += route_load
    print(f"Total distance of all routes: {total_distance} m")
    print(f"Total load of all routes: {total_load}")

def main():
    """Solve the CVRP problem."""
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

    # Create and register a transit callback.   
    # [START transit_callback]
    def distance_callback(from_index, to_index):
        """Returns the distance between the two nodes."""
        # Convert from routing variable Index to distance matrix NodeIndex.
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return data["distance_matrix"][from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    # [END transit_callback]

    # Define cost of each arc.
    # [START arc_cost]
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
    # [END arc_cost]

    # Add Capacity constraint.
    # [START capacity_constraint]
    def demand_callback(from_index):
        """Returns the demand of the node."""
        # Convert from routing variable Index to demands NodeIndex.
        from_node = manager.IndexToNode(from_index)

# Las siguientes lineas representan el nodo repositorio
# Eliminar si no hay repositorio
#        Para el nodo dump, usar demanda 0 y manejar la descarga de otra manera
#        O usar un valor negativo más conservador
        if from_node == data["dump_node"]:
            # En lugar de -max_capacity * 2, usar un valor que permita descargar
            # pero que sea más manejable para el solver
            max_capacity = max(data["vehicle_capacities"])
            # Retornar un valor negativo que sea suficiente pero no excesivo
            return -max_capacity  # Suficiente para descargar cualquier carga posible

        return data["demands"][from_node]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,  # null capacity slack
        data["vehicle_capacities"],  # vehicle maximum capacities
        True,  # start cumul to zero
        "Capacity",
    )
    # [END capacity_constraint]

   # IMPORTANTE: Obtener la dimensión de capacidad después de crearla
    capacity_dimension = routing.GetDimensionOrDie("Capacity")
    
    # Permitir que el nodo dump pueda resetear la capacidad a 0
    # Esto es importante para que el dump pueda descargar correctamente
    dump_index = manager.NodeToIndex(data["dump_node"])

    # CORRECCIÓN: Forzar que el dump sea el último nodo real antes del End
# Estrategia: Prohibir que cualquier nodo real (excepto el dump) tenga un arco directo al End
# Esto fuerza que el último nodo antes del End sea el dump

    for vehicle_id in range(data["num_vehicles"]):
        end_index = routing.End(vehicle_id)
        
        # Para cada nodo en la matriz (nodos reales)
        for node_id in range(len(data["demands"])):
            # Skip el depot (no es un nodo que se visite en medio de la ruta)
            # El Start ya puede ir directamente a End si el vehículo no se usa
            if node_id == data["depot"]:
                continue
                
            node_index = manager.NodeToIndex(node_id)
            
            # Si NO es el dump, prohibir el arco directo hacia End
            # Solo el dump puede ir directamente al End
            if node_id != data["dump_node"]:
                routing.solver().Add(
                    routing.NextVar(node_index) != end_index
                )  
                      
    # Setting first solution heuristic.
    # [START parameters]
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.FromSeconds(10)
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
        print("No se encontró solución!")
    #     print("Posibles causas:")
    #     print("1. Las restricciones de capacidad pueden ser muy estrictas")
    #     print("2. El nodo dump puede no ser accesible")
    #     print("3. La demanda negativa puede estar causando problemas")
    #     print("\nVerificando configuración...")
    #     print(f"Tamaño de matriz de distancias: {len(data['distance_matrix'])}x{len(data['distance_matrix'][0])}")
    #     print(f"Número de nodos en demandas: {len(data['demands'])}")
    #     print(f"Nodo dump: {data['dump_node']}")
    #     print(f"Demanda del dump: {data['demands'][data['dump_node']]}")
    # # [END print_solution]


if __name__ == "__main__":
    main()
# [END program]