import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

def visualizar(figsize=(8, 6), titulo=None, network=None):
    if network==None:
        return
    
    G = nx.DiGraph() 
    pos = {}         
    
    n_layers = len(network.activation)
    max_neurons = max(n.shape[0] for n in network.activation)
    
    # --- 1. Crear Nodos, Posiciones y Etiquetas de Activación ---
    
    for i in range(n_layers):
        layer_size = network.activation[i].shape[0]
        y_offset = (max_neurons - layer_size) / 2
        
        for j in range(layer_size):
            node_id = f"L{i}_N{j}"
            pos[node_id] = (i * 2, -(j + y_offset)) # Multiplicamos x por 2 para más espacio
            
            # Obtener la activación actual de la neurona
            activation = network.activation[i][j, 0]
            
            # Crear la etiqueta del nodo: muestra Activación (A)
            node_label = f"A: {activation:.2f}"
            
            # Para capas ocultas y de salida, añadir el bias si está disponible
            if i > 0:
                bias = network.biases[i-1][j, 0]
                node_label += f"\nB: {bias:.2f}"

            G.add_node(node_id, layer=i, label=node_label, activation=activation)

    # --- 2. Crear Aristas y Etiquetas de Pesos ---
    
    edge_labels = {} # Diccionario para almacenar las etiquetas de las aristas (pesos)
    edge_weights = [] # Lista para almacenar los pesos para el ancho de línea
    
    for i in range(len(network.weights)):
        weights_matrix = network.weights[i]
        
        n_curr = weights_matrix.shape[0] # Filas de W (neuronas en L_i+1)
        n_prev = weights_matrix.shape[1] # Columnas de W (neuronas en L_i)
        
        for j in range(n_curr): # Neurona target (L_i+1)
            for k in range(n_prev): # Neurona source (L_i)
                source_node = f"L{i}_N{k}"
                target_node = f"L{i+1}_N{j}"
                
                weight_value = weights_matrix[j, k] 
                G.add_edge(source_node, target_node, weight=weight_value)
                
                # Etiqueta de la arista: solo muestra el peso (W)
                edge_labels[(source_node, target_node)] = f"{weight_value:.2f}"
                edge_weights.append(abs(weight_value + 1) * 1.5) # Usar valor absoluto para ancho, escalar
    
    # --- 3. Dibujar el Grafo ---
    
    plt.figure(figsize=figsize)
    
    # Colores de nodo basados en la activación
    activation_values = [nx.get_node_attributes(G, 'activation')[n] for n in G.nodes]
    
    # Dibujar nodos
    nodes = nx.draw_networkx_nodes(G, pos, node_color=activation_values, 
                                    cmap=plt.cm.coolwarm, node_size=2000, alpha=0.9)
    if nodes:
        # Añadir barra de color (colorbar) para la activación si existen nodos
        plt.colorbar(nodes, ax=plt.gca(), label='Activación (A)')

    # Dibujar aristas
    nx.draw_networkx_edges(G, pos, edge_color='gray', width=edge_weights, alpha=0.7)
    
    # Dibujar etiquetas de nodo (Activación y Bias)
    node_labels = nx.get_node_attributes(G, 'label')
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=9, font_color='black')
    
    # Dibujar etiquetas de arista (Peso)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='darkgreen', 
                                    font_size=9, bbox={"alpha": 0.5, "facecolor": "white"})

    if(titulo != None):
        plt.title(titulo, fontsize=16)
    else:
        plt.title("Estructura Detallada (Activación, Peso y Bias)", fontsize=16)
    plt.axis('off') 
    plt.show()