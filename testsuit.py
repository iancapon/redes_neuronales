import numpy as np
from netplus import MLP
from visual import visualizar
import random

def test1():
    red_neuronal = MLP([2,2])

    input = np.array([2,3]).reshape(-1,1)
    red_neuronal.biases[0] = np.array([0.5,0.2]).reshape(-1,1)
    red_neuronal.weights[0] = np.array([[0,-0.5],[1,0]])
    #print(red_neuronal.weights[0])
    
    red_neuronal.forward_propagation(input)
    
    print(red_neuronal.cost(target=np.array([1,1]).reshape(-1,1)))
    
    visualizar(network=red_neuronal, titulo="red simple")


def generate_ideal_xor_data(num_muestras, noise_level=0.1):
    """
    Genera datos de entrenamiento para XOR (2 entradas) basados en los 
    4 casos binarios ideales, añadiendo un poco de ruido.
    """
    training_data = []
    
    # 4 casos ideales de entrada: (0,0), (0,1), (1,0), (1,1)
    ideal_inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    # 4 casos ideales de salida (XOR): 0, 1, 1, 0
    ideal_targets = np.array([[0], [1], [1], [0]])
    
    # Repetimos cada caso ideal hasta alcanzar num_muestras
    samples_per_case = num_muestras // 4
    
    for i in range(4):
        x_ideal = ideal_inputs[i].reshape(-1, 1) # (2, 1)
        y_ideal = ideal_targets[i].reshape(-1, 1) # (1, 1)
        
        for _ in range(samples_per_case):
            # Agregar ruido para evitar sobreajuste a los valores exactos (0.0 o 1.0)
            noise = (np.random.rand(2, 1) - 0.5) * 2 * noise_level 
            
            # Crear la entrada ruidosa y asegurar que esté entre 0 y 1
            x_noisy = np.clip(x_ideal + noise, 0.0, 1.0)
            
            training_data.append((x_noisy, y_ideal))
            
    random.shuffle(training_data) # Mezclar al final
    return training_data

# Ejemplo de uso:
# training_data = generate_ideal_xor_data(num_muestras=1000)

def test2():
    num_muestras = 1000
    training_data = generate_ideal_xor_data(num_muestras, 0.1)
    
    red = MLP([2, 10, 1])
    epocas = 500 # <- Aumentar drásticamente las épocas
    
    print("entrenando...")
    red.back_propagation(training_data = training_data, epochs = epocas, mini_batches_count = 10, learning_rate = 0.5)
    print("listo.")
    
    tests = []
    tests.append([np.array([0,0]).reshape(-1,1),np.array([0]).reshape(-1,1)]) 
    tests.append([np.array([0,1.0]).reshape(-1,1),np.array([1]).reshape(-1,1)]) 
    tests.append([np.array([1.0,0]).reshape(-1,1),np.array([1]).reshape(-1,1)]) 
    tests.append([np.array([1.0,1.0]).reshape(-1,1),np.array([0]).reshape(-1,1)]) 
    
    for t in tests:
        red.forward_propagation(t[0])
        costo = red.cost(t[1])
        visualizar(titulo = f"XOR: Costo: {costo}", network = red)
    
        
def main():
    #test1()
    test2()
main()