import numpy as np
import random

class MLP:
    def __init__(self, dimensionsPerLayer):
        self.activation=[]
        self.biases=[]
        self.weights=[]
        for n in dimensionsPerLayer:
            self.activation.append(np.zeros(shape=(n,1)))
        for l in range(1, len(dimensionsPerLayer)):
            self.weights.append(np.random.rand(dimensionsPerLayer[l], dimensionsPerLayer[l-1]))
            self.biases.append(np.random.rand(dimensionsPerLayer[l],1))
        
    def z_function(self, input, weights, biases):
        n_cols_weights = weights.shape[1]
        n_rows_input = input.shape[0]
        ## 
        if n_cols_weights != n_rows_input:
            raise ValueError(f"❌ Error (Matrix multiplication): Dimensiones de weights -> {weights.shape} Dimensiones de input -> {input.shape}")
        try:
            mult = np.dot(weights, input) 
            if mult.shape[0] != biases.shape[0]:
                    raise ValueError(f"❌ Error (Matrix addition): dimensiones no matchean para la suma")
            return mult + biases
        except ValueError as e:
            print("Error en la operacion de matrices: ",  e)
            
    def a_function(self, input):
        if input.ndim != 2: ## debe tener 2 dimensiones
            raise ValueError("Error con la funcion de activacion tipo 1")
        if input.shape[1] == 1: ## debe ser una columna
            return 1 / (1 + np.exp(-input)) # aplica la funcion sigmoide a cada escalar del vector columna
        else:
            raise ValueError("Error con la funcion de activacion tipo 2")
        
    def forward_propagation(self, input):
        if input.shape[0] != self.activation[0].shape[0]:
            raise ValueError(f"❌ Error: input no tiene la dimension de la misma fila de activacion")
        
        self.activation[0] = input
        for i in range(len(self.weights)):
            z_value = self.z_function(self.activation[i],self.weights[i],self.biases[i])
            self.activation[i+1] = self.a_function(z_value)
            
            
        return self.activation[-1]
    
    def cost(self, target):
        return np.sum((self.activation[-1] - target)**2)
        
    def back_propagation_gradient(self, target):
        L = len(self.activation) - 1
        nabla_weight = [np.zeros(w.shape) for w in self.weights]
        nabla_biases = [np.zeros(b.shape) for b in self.biases]
        
        ######### OUTPUT LAYER
        dCdA = 2 * (self.activation[L] - target)
        sigma_prime = self.activation[L] * (1 - self.activation[L])
        
        delta_l =  dCdA * sigma_prime # de la output layer
        
        nabla_weight[L-1] = np.dot(delta_l, self.activation[L-1].T)
        nabla_biases[L-1] = delta_l
        
        ##### BACK PROPAGATION
        for l in range(L-1, 0, -1):
            sigma_prime = self.activation[l] * (1 - self.activation[l])
            delta_l = np.dot(self.weights[l].T, delta_l) * sigma_prime ## --> len(self.weights) +1 == len(self.activation)
            
            nabla_weight[l-1] = np.dot(delta_l, self.activation[l-1].T)
            nabla_biases[l-1] = delta_l
        
        return (nabla_weight, nabla_biases)
    
    def back_propagation(self, training_data, epochs, mini_batches_count, learning_rate):       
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
                nabla_w_sum = [np.zeros(w.shape) for w in self.weights]
                nabla_b_sum = [np.zeros(b.shape) for b in self.biases]
                
                num_layers_to_update = len(self.weights) # para acumular de una
                
                for input, target in minibatch: ## Recorrer la tupla (x, y)
                    self.forward_propagation(input)
                    (nabla_w, nabla_b) = self.back_propagation_gradient(target)
                    
                    for k in range(num_layers_to_update): ## Acumular los gradientes
                        nabla_w_sum[k] += nabla_w[k]
                        nabla_b_sum[k] += nabla_b[k]
                    
                num_samples = len(minibatch)
                
                for k in range(num_layers_to_update):
                    # Average the gradients and apply learning rate
                    avg_grad_w = nabla_w_sum[k] * (learning_rate / num_samples)
                    avg_grad_b = nabla_b_sum[k] * (learning_rate / num_samples)
                    
                    # Update parameters (k is the correct index for self.weights and self.biases)
                    self.weights[k] -= avg_grad_w
                    self.biases[k] -= avg_grad_b