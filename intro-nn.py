import math
import numpy as np
import matplotlib.pyplot as plt

# StatQuest: The Essential Main Ideas of Neural Networks

# toy dataset
#  first element in inner array is dosage, a feature
#  second element in inner array is class, effective (1) or innefective (0)
dataset = np.array([
    [0,0],
    [0.1,0],
    [0.2,0],
    [0.4,1],
    [0.5,1],
    [0.6,1],
    [0.8,0],
    [0.9,0],
    [1,0]
]);

def nn(dosage, verbose=False):
    # input layer - the dosage
    input_node = dosage
    if verbose:
        print(f'input: {input_node}')

    # hidden layers

    # a
    weight_a = -34.4
    bias_a = 2.14
    function_output_a = activation_function(input_node * weight_a + bias_a)
    post_function_weight_a = -1.3
    function_output_a = function_output_a * post_function_weight_a
    if verbose:
        print(f'a: {function_output_a}')

    # b
    weight_b = -2.52
    bias_b = 1.29
    function_output_b = activation_function(input_node * weight_b + bias_b)
    post_function_weight_b = 2.28
    function_output_b = function_output_b * post_function_weight_b
    if verbose:
        print(f'b: {function_output_b}')

    # output layer
    sum_bias = -0.58
    sum = function_output_a + function_output_b + sum_bias
    output_node = sum
    if verbose:
        print(f'output: {output_node}')
        print('---')
    return output_node

def activation_function(x):
    # f(x) = log(1 + e**x)
    return math.log(1 + math.exp(x))

def main():
    curve_dataset = np.array([])
    for point in dataset:
        output = nn(point[0])
        curve_dataset = np.append(curve_dataset, output)
    print(curve_dataset)

    curve_range = np.array([])
    for point in range(0,100):
        output = nn(point/100)
        curve_range = np.append(curve_range, output)
    print(curve_range)

    # TODO 
    # - [ ] plot curves
    # - [ ] understand prediction

if __name__ == '__main__':
    main()
