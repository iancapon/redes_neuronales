import random
import numpy as np
from net2 import Network
from visual import visualizar

def test1():
    net = Network([2, 2, 2])
    input = np.array([1,1]).reshape(-1,1)
    expected = np.array([1,1]).reshape(-1,1)
    
    print("cost: \n",net.forw_propagation(input))
    net.print()
    
    (gr_w, gr_b) = net.back_propagation(expected)
    print("gradient weight:\n", gr_w)
    print("gradient biases:\n", gr_b)
              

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

def test2():
    num_muestras = 1000
    training_data = generate_ideal_xor_data(num_muestras, 0.1)
    
    red = Network([2, 10, 1])
    epocas = 500 # <- Aumentar drásticamente las épocas
    
    print("entrenando...")
    red.train(training_data = training_data, epochs = epocas, mini_batches_count = 10, learning_rate = 0.5)
    print("listo.")
    
    tests = []
    tests.append([np.array([0,0]).reshape(-1,1),np.array([0]).reshape(-1,1)]) 
    tests.append([np.array([0,1.0]).reshape(-1,1),np.array([1]).reshape(-1,1)]) 
    tests.append([np.array([1.0,0]).reshape(-1,1),np.array([1]).reshape(-1,1)]) 
    tests.append([np.array([1.0,1.0]).reshape(-1,1),np.array([0]).reshape(-1,1)]) 
    
    for t in tests:
        print("test:\n",t)
        print("res:\n",red.forw_propagation(t[0]).activations)
        
        print("cost: ",red.cost(t[1]))
        print()
        
        #visualizar(figsize=(8,6), titulo="", network=red)
        
        
       
def main(): 
    #test1()
    test2()
main()