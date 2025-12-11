import random
import numpy as np

# np.zeros((filas, columnas))
'''

'''
class InputLayer:
    def __init__(self, curr_layer):
        self.activations = np.zeros((curr_layer, 1), dtype=float)

    def calculate_forward(self, input):
        self.activations = input
        return self.activations
    
    def print(self, info="input"):
        print(info)
        print("INPUTS")
        print(self.activations)
    
class Layer:
    def __init__(self, prev_layer, curr_layer):
        
        self.activations = np.zeros((curr_layer, 1), dtype=float)
        self.weights = np.zeros((curr_layer, prev_layer), dtype=float)
        self.biases = np.zeros((curr_layer, 1), dtype=float)
        
        self.weights = self.randomize_matriz(self.weights, (-1,1))
        self.biases = self.randomize_matriz(self.biases, (-1,1))

    def randomize_matriz(self, matrix, range):
        min, max = range
        shape = matrix.shape
        return  np.random.uniform(min, max, size=shape) 
    
    def sigmoid(self, z):
        return 1 / ( 1 + np.exp(-z) )
        
    def calculate_forward(self, prev_activations):
        z = np.dot(self.weights, prev_activations) + self.biases
        a = self.sigmoid(z)
        self.activations = a
        
        return self.activations # o capaz el costo
    
    def cost(self, expected):
        
        return (self.activations - expected)**2
    
    def print(self, info="layer"):
        print(info)
        print("ACTIVATIONS")
        print(self.activations)
        print("WEIGHTS")
        print(self.weights)
        print("BIASES")
        print(self.biases)
    
    
class Network:
    def __init__(self, neurons_per_layer):
        self.layers = []
        layers = len(neurons_per_layer)
        self.layers.append(InputLayer(neurons_per_layer[0]))
        
        for i in range(1, layers):
            n_prev = neurons_per_layer[i-1]
            n_curr = neurons_per_layer[i]
            self.layers.append(Layer(n_prev, n_curr))
            
    def forw_propagation(self, input_layer):
        previous_layer = self.layers[0].calculate_forward(input_layer)
        
        for i in range(1, len(self.layers)):
            current_layer = self.layers[i].calculate_forward(previous_layer)
            previous_layer = current_layer # para claridad...
        
        return self.layers[-1]
    
    def cost(self, expected):
        return 0.5 * np.sum((self.layers[-1].activations - expected)**2)
    
    
    def back_propagation(self, expected):
        grad_weights = [np.zeros(self.layers[l].weights.shape) for l in range(1, len(self.layers))]
        grad_biases = [np.zeros(self.layers[l].biases.shape) for l in range(1, len(self.layers))]

        L = len(self.layers) - 1
        
        ##### ultima layer
        dC_da = (self.layers[L].activations - expected)
        da_dz = self.layers[L].activations * (1 - self.layers[L].activations)
        
        delta = dC_da * da_dz
        
        grad_weights[L - 1] = np.dot(delta, self.layers[L].activations.T) # pq transversa?
        grad_biases[L-1] = delta
        
        #### back propagation
        for l in range(L-1, 0, -1):
            da_dz = self.layers[l].activations * (1 - self.layers[l].activations)
            delta = np.dot(self.layers[l+1].weights.T, delta) * da_dz 
            
            grad_weights[l-1] = np.dot(delta, self.layers[l-1].activations.T)
            grad_biases[l-1] = delta 
            
        return (grad_weights, grad_biases) #### ES UN POCO MÁS CLARO, PERO SIGUE SIENDO CONFUSO
    
    
    def train(self, training_data, epochs, mini_batches_count, learning_rate): 
        for epoch in range(epochs):
            # Mezclamos los datos en cada época (mejora la convergencia)
            random.shuffle(training_data) 
            
            # Create mini-batches
            minibatch_size = len(training_data) // mini_batches_count
            minibatches = [
                training_data[k:k + minibatch_size]
                for k in range(0, len(training_data), minibatch_size)
            ]
        
            # Iterar sobre todos los mini-batches (usando el 100% de los datos)
            for minibatch in minibatches: 
                nabla_w_sum = [np.zeros(self.layers[l].weights.shape) for l in range(1, len(self.layers))]
                nabla_b_sum = [np.zeros(self.layers[l].biases.shape) for l in range(1, len(self.layers))]
                
                num_layers_to_update = len(self.layers) - 1 # para acumular de una
                
                for input, target in minibatch: ## Recorrer la tupla (x, y)
                    self.forw_propagation(input)
                    (nabla_w, nabla_b) = self.back_propagation(target)
                    
                    for k in range(num_layers_to_update): ## Acumular los gradientes
                        nabla_w_sum[k] += nabla_w[k]
                        nabla_b_sum[k] += nabla_b[k]
                    
                num_samples = len(minibatch)
                
                for k in range(num_layers_to_update):
                    # Average the gradients and apply learning rate
                    avg_grad_w = nabla_w_sum[k] * (learning_rate / num_samples)
                    avg_grad_b = nabla_b_sum[k] * (learning_rate / num_samples)
                    
                    # Update parameters (k is the correct index for self.weights and self.biases)
                    self.layers[k+1].weights -= avg_grad_w
                    self.layers[k+1].biases -= avg_grad_b
    
    def print(self, info = "network"):
        print(info)
        for i in range(len(self.layers)):
            l = self.layers[i]
            l.print(f"[{i}]")
            print()
        
