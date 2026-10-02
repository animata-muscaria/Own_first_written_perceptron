import random

class Perceptron:
    # init, weights, bias and learning rate are initialized

    def __init__(self,input_size, learning_rate= 0.1):
        self.weights =[random.uniform(-1,1) for _ in range(input_size)]
        self.bias =random.uniform(-1,1)
        self.learning_rate = learning_rate
        

     # weights are multiplied
    def predict(self,inputs):
        weighted_sum = sum(w*x for w,x in zip(self.weights,inputs)) +self.bias
        return self.activation(weighted_sum)
    # activation function is being called
    def activation(self,x):
        return 1 if x>=0 else 0

    def train(self, training_data):
        while True:
            error_count = 0  # error counter is reset to 0
            
            for inputs, expected in training_data:  # go through trainings data 
                prediction = self.predict(inputs)   # make prediction
                error = expected - prediction       # calculate error
                
                if error != 0:  # If the prediction is incorrect, the weights will change
                    for i in range(len(self.weights)):
                        self.weights[i] = self.weights[i]+self.learning_rate*error*inputs[i] # weight correcture
                    self.bias = self.bias+self.learning_rate*error            # bias adjustment
                    error_count += 1           # a error occured
            
            if error_count==0: #error counter stops the whole thing
                break
            self.learning_rate=self.learning_rate*0.99
    
   
    
p = Perceptron(2)
training_data = [
    ([0, 0], 0),
    ([0, 1], 0),
    ([1, 0], 0),
    ([1, 1], 1)
]
p.train(training_data)
test= [[0,0],[0,1],[1,1],[1,0],[1,1]]
for pair in test:
    result=p.predict(pair)
    print(result)


